import argparse
import json
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.long_finetune.config import accumulation_steps, load_settings, pipeline_config
from experiments.long_finetune.state import check_run_directory, latest_checkpoint, write_json


@contextmanager
def measure_phase(accelerator):
    import torch

    cuda = accelerator.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(accelerator.device)
        torch.cuda.reset_peak_memory_stats(accelerator.device)
    stats = {}
    start = time.perf_counter()
    try:
        yield stats
    finally:
        if cuda:
            torch.cuda.synchronize(accelerator.device)
        stats.update(
            seconds=time.perf_counter() - start,
            peak_allocated_gib=torch.cuda.max_memory_allocated(accelerator.device) / 2 ** 30 if cuda else None,
            peak_reserved_gib=torch.cuda.max_memory_reserved(accelerator.device) / 2 ** 30 if cuda else None,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Distributed long fine-tuning with metrics after every epoch")
    parser.add_argument("--config", default="experiments/long_finetune/configs/asyndm_optim.json")
    parser.add_argument("--resume", choices=["latest"], help="Resume the latest completed training epoch")
    for key in ("name", "output_root", "dataset", "pretrained_model", "items_file", "clip_model", "qwen_model"):
        parser.add_argument(f"--{key}")
    parser.add_argument("--mode", choices=["sync", "asyndm", "ltg", "masked_ltg"])
    parser.add_argument("--mask_source", choices=["attention", "dataset"])
    parser.add_argument("--mask_type", choices=["mean", "robust", "optim"])
    parser.add_argument("--mixed_precision", choices=["no", "bf16", "fp16"])
    parser.add_argument("--metrics_device", choices=["auto", "cpu"])
    parser.add_argument("--datasets", nargs="+")
    for key in ("epochs", "batch_size", "global_batch_size", "samples_per_prompt", "score_batch_size",
                "seed", "ltg_block_size"):
        parser.add_argument(f"--{key}", type=int)
    for key in ("lr", "ltg_loc", "ltg_scale", "ltg_std"):
        parser.add_argument(f"--{key}", type=float)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {key: value for key, value in vars(args).items() if key not in ("config", "resume")}
    settings = load_settings(args.config, overrides)

    import torch
    import accelerate
    from accelerate import Accelerator, DataLoaderConfiguration
    from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, set_seed
    from packaging.version import Version
    from experiments.mask_ablation.storage import run_lock
    from experiments.long_finetune.evaluation import collective_stage, evaluate_epoch, gather_rows
    from experiments.long_finetune.setup import prepare_training_pipeline
    from experiments.long_finetune.training import NoisePredictor, register_checkpoint_hooks, train_epoch
    from finetuning.asyndm import load_attention_item_maps
    from utils.setup import prepare_dataloaders, prepare_optimizer

    if Version(accelerate.__version__) < Version("1.10.1"):
        raise RuntimeError("Use accelerate>=1.10.1 (see requirements.txt), including its PyTorch 2.6+ resume support")
    steps = accumulation_steps(settings["global_batch_size"], settings["batch_size"], int(os.environ.get("WORLD_SIZE", 1)))
    accelerator = Accelerator(
        mixed_precision=settings["mixed_precision"], gradient_accumulation_steps=steps,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True),
                         InitProcessGroupKwargs(timeout=timedelta(hours=4))],
    )
    config = pipeline_config(settings, accelerator.num_processes)
    if config.finetune.grad_accumulation_steps != steps:
        raise ValueError("WORLD_SIZE disagrees with Accelerator; launch with accelerate or torchrun")
    run_dir = Path(settings["output_root"]).expanduser().resolve() / settings["name"]

    with ExitStack() as stack:
        with collective_stage(accelerator):
            if accelerator.is_main_process:
                stack.enter_context(run_lock(run_dir))
                settings_path = run_dir / "experiment.json"
                check_run_directory(run_dir, settings, accelerator.num_processes, resume=bool(args.resume))
                if settings_path.exists() and not args.resume:
                    accelerator.print("[Run] Only startup config files found; restarting from epoch 1", flush=True)
                write_json(settings_path, {"settings": settings, "world_size": accelerator.num_processes,
                                           "gradient_accumulation_steps": steps})
                write_json(run_dir / "config.json", json.loads(config.to_json_best_effort()))

        set_seed(settings["seed"])
        if config.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
        with collective_stage(accelerator):
            pipeline = prepare_training_pipeline(config, accelerator)
            if pipeline.unet.config.sample_size != 64:
                raise ValueError("This experiment uses the repository's 64x64 latent / 512x512 image setup")
            if pipeline.scheduler.config.prediction_type not in ("epsilon", "v_prediction"):
                raise ValueError("Only epsilon and v_prediction training are supported")
            pipeline.vae.eval()
            pipeline.text_encoder.eval()
            item_maps = None
            if settings["mode"] in ("asyndm", "masked_ltg") and settings["mask_source"] == "attention":
                item_maps = load_attention_item_maps(config)

        # The pipeline keeps the bare UNet for mask probes/inference. All differentiable
        # training passes go through this DDP-wrapped module, which owns the same weights.
        predictor = accelerator.prepare_model(NoisePredictor(pipeline.unet, pipeline.scheduler))
        optimizer = prepare_optimizer(config, pipeline, accelerator)
        with collective_stage(accelerator):
            loader = prepare_dataloaders(config, pipeline, accelerator)
            if not len(loader):
                raise ValueError("Empty training dataloader")
        register_checkpoint_hooks(accelerator, pipeline.unet)
        set_seed(settings["seed"], device_specific=True)
        accelerator.print(
            f"[Run] {run_dir}\nmode={settings['mode']} GPUs={accelerator.num_processes} "
            f"per_GPU_batch={settings['batch_size']} accumulation={steps} "
            f"global_batch={settings['global_batch_size']}", flush=True,
        )

        start = 0
        if args.resume:
            checkpoint = latest_checkpoint(run_dir)
            progress = json.loads((checkpoint / "progress.json").read_text(encoding="utf-8"))
            start = progress["epoch"]
            if start > settings["epochs"]:
                raise ValueError("Requested epochs is less than the saved epoch")
            accelerator.load_state(str(checkpoint))
            accelerator.print(f"[Resume] Loaded epoch {start}", flush=True)
            if not (checkpoint / "metrics_complete.json").exists():
                evaluate_epoch(config, settings, accelerator, pipeline, run_dir, start)

        for epoch in range(start, settings["epochs"]):
            epoch_start = time.perf_counter()
            with measure_phase(accelerator) as training_stats:
                progress = train_epoch(config, settings["mode"], accelerator, pipeline,
                                       predictor, loader, optimizer, epoch, item_maps)
            checkpoint = run_dir / "checkpoints" / f"epoch_{epoch + 1:04}"
            with collective_stage(accelerator):
                accelerator.save_state(str(checkpoint))
            with collective_stage(accelerator):
                if accelerator.is_main_process:
                    # Written last: a directory without this marker is not resumable.
                    write_json(checkpoint / "progress.json", progress)
                    accelerator.print(f"[Train] Saved epoch {epoch + 1}: {progress}", flush=True)
            with measure_phase(accelerator) as evaluation_stats:
                evaluate_epoch(config, settings, accelerator, pipeline, run_dir, epoch + 1)
            runtime = gather_rows([{
                "rank": accelerator.process_index, "training": training_stats,
                "evaluation": evaluation_stats, "epoch_seconds": time.perf_counter() - epoch_start,
            }], accelerator)
            with collective_stage(accelerator):
                if accelerator.is_main_process:
                    runtime_path = run_dir / "runtime.json"
                    history = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else []
                    history = [row for row in history if row["epoch"] != epoch + 1]
                    history.append({"epoch": epoch + 1, "ranks": runtime})
                    write_json(runtime_path, history)
                    duration = max(row["epoch_seconds"] for row in runtime)
                    remaining = duration * (settings["epochs"] - epoch - 1) / 3600
                    print(f"[Runtime] epoch={epoch + 1} total={duration / 3600:.2f}h "
                          f"estimated_remaining={remaining:.2f}h; per-rank memory/timing: {runtime_path}", flush=True)
        accelerator.wait_for_everyone()
        accelerator.end_training()


if __name__ == "__main__":
    main()
