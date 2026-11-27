import copy
import json
import random
import traceback
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist
from diffusers import DDIMScheduler
from PIL import Image

from finetuning.metrics import make_metric_evaluator, release_metric_memory, save_metric_record
from metrics.gen_images import configure_prompt_set, dataset_image_folder_name, generate_metric_images
from .state import aggregate_scores, shard, write_json


def gather_rows(rows, accelerator):
    if accelerator.num_processes == 1:
        return rows
    gathered = [None] * accelerator.num_processes
    dist.all_gather_object(gathered, rows)
    return [row for rank_rows in gathered for row in rank_rows]


@contextmanager
def collective_stage(accelerator):
    """Report a local evaluation/I/O failure on every rank before the next collective."""
    errors = []
    try:
        yield
    except Exception:
        errors = [f"rank {accelerator.process_index}:\n{traceback.format_exc()}"]
    errors = gather_rows(errors, accelerator)
    if errors:
        raise RuntimeError("Distributed stage failed:\n" + "\n".join(errors))


@contextmanager
def evaluation_state(pipeline, accelerator):
    scheduler, training = pipeline.scheduler, pipeline.unet.training
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cudnn = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    devices = [accelerator.device.index] if accelerator.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            pipeline.unet.eval()
            pipeline.scheduler = DDIMScheduler.from_config(scheduler.config)
            yield
    finally:
        pipeline.scheduler = scheduler
        pipeline.unet.train(training)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = cudnn


def evaluate_epoch(config, settings, accelerator, pipeline, run_dir, epoch):
    rank, world = accelerator.process_index, accelerator.num_processes
    jobs = []
    for dataset in config.logging.metrics_datasets:
        eval_config = copy.deepcopy(config)
        configure_prompt_set(eval_config, dataset)
        folder = dataset_image_folder_name(dataset, config.sample.attn_mask_threshold_type)
        jobs.append((dataset, run_dir / "eval_images" / f"epoch_{epoch}" / folder, eval_config))
    count = settings["samples_per_prompt"]
    samplers = ("DM", "AsynDM")
    records = {}
    with evaluation_state(pipeline, accelerator):
        with collective_stage(accelerator), torch.no_grad(), accelerator.autocast():
            for dataset, directory, eval_config in shard(jobs, rank, world):
                print(f"[Metrics rank={rank}] epoch={epoch} generate {dataset}", flush=True)
                generate_metric_images(eval_config, accelerator, pipeline, str(directory),
                                       samples_per_prompt=count, rng_mode="stream")
        tasks = [(dataset, directory, sampler, i, prompt)
                 for dataset, directory, cfg in jobs for sampler in samplers
                 for i, prompt in enumerate(list(cfg.prompt) * count)]
        local_tasks = shard(tasks, rank, world)
        # The DDP-owned UNet must stay on its device. Frozen encoders may be offloaded.
        frozen = [(model, next(model.parameters()).device) for model in (pipeline.vae, pipeline.text_encoder)]
        try:
            for model, _ in frozen:
                model.to("cpu")
            release_metric_memory()
            for metric in ("clip", "qwen"):
                rows, evaluator = [], None
                with collective_stage(accelerator):
                    try:
                        device = str(accelerator.device) if settings["metrics_device"] == "auto" else "cpu"
                        if local_tasks:
                            evaluator = make_metric_evaluator(metric, config.logging, device)
                        batch_size = settings["score_batch_size"]
                        for start in range(0, len(local_tasks), batch_size):
                            batch = local_tasks[start:start + batch_size]
                            images = []
                            try:
                                for _, directory, sampler, index, _ in batch:
                                    with Image.open(directory / f"{index:05}_{sampler}.png") as image:
                                        images.append(image.convert("RGB"))
                                values = evaluator.evaluate_scores(images, [task[4] for task in batch])
                                if len(values) != len(batch):
                                    raise ValueError("Expected one score per image")
                                rows.extend({"dataset": task[0], "sampler": task[2], "index": task[3],
                                             "score": float(value)} for task, value in zip(batch, values))
                            finally:
                                for image in images:
                                    image.close()
                    finally:
                        del evaluator
                        release_metric_memory()
                rows = gather_rows(rows, accelerator)
                with collective_stage(accelerator):
                    if accelerator.is_main_process:
                        for dataset, directory, cfg in jobs:
                            for sampler in samplers:
                                selected = [row for row in rows if row["dataset"] == dataset and row["sampler"] == sampler]
                                score, per_prompt, per_image = aggregate_scores(selected, len(cfg.prompt), count)
                                record = records.setdefault((dataset, sampler), {
                                    "epoch": epoch, "dataset": dataset, "sampler": sampler,
                                    "attn_mask_threshold_type": config.sample.attn_mask_threshold_type,
                                    "num_images": len(cfg.prompt) * count, "num_prompts": len(cfg.prompt),
                                    "samples_per_prompt": count, "rng_mode": "stream",
                                    "images_dir": directory.relative_to(run_dir).as_posix(),
                                })
                                record[metric] = score
                                record[f"{metric}_per_prompt"] = per_prompt
                                record[f"{metric}_per_image"] = per_image
                                save_metric_record(run_dir / "metrics.json", record)
                                print(f"[Metrics] epoch={epoch} {dataset} {sampler} {metric}={score:.6f}", flush=True)
        finally:
            for model, device in frozen:
                model.to(device)
            release_metric_memory()
    with collective_stage(accelerator):
        if accelerator.is_main_process:
            history = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            best = {}
            for row in history:
                for metric in ("clip", "qwen"):
                    if metric not in row:
                        continue
                    key = f"{row['dataset']}/{row['sampler']}/{metric}"
                    if key not in best or row[metric] > best[key]["score"]:
                        best[key] = {"epoch": row["epoch"], "score": row[metric],
                                     "checkpoint": f"checkpoints/epoch_{row['epoch']:04}/adapter.pt"}
            write_json(run_dir / "best.json", best)
            write_json(run_dir / "checkpoints" / f"epoch_{epoch:04}" / "metrics_complete.json", {"epoch": epoch})
