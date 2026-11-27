import argparse
import gc
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parents[1]
    # Direct execution needs the package root, without local config.py shadowing config/.
    sys.path[:] = [str(project_root)] + [
        entry for entry in sys.path
        if Path(entry).resolve() not in (script_dir, project_root)
    ]
    __package__ = "experiments.mask_ablation"

import torch
from ml_collections import ConfigDict
from PIL import Image

from metrics.gen_images import generate_metric_images

from .config import metric_options, resolve_experiment
from .report import write_summary
from .storage import (
    append_scores, generation_complete, load_run, prepare_run, read_json, read_scores, run_lock, write_json,
)


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate(resolved, run_dir):
    pending = [name for name in resolved["datasets"] if not generation_complete(run_dir / name, resolved, name)]
    if not pending:
        print("[Ablation] All image sets are complete; generation skipped", flush=True)
        return
    if resolved.get("schema_version") == 3:
        raise ValueError("This run used the retired batch-first generation protocol. "
                         "Start a new run with --config to match metrics/gen_images.py; "
                         "completed old image sets can still be scored with --stage score.")
    from utils.setup import prepare_accelerator, prepare_pipeline

    config = ConfigDict(resolved["pipeline_config"])
    if torch.cuda.is_available():
        torch.cuda.set_device(config.dev_id)
    accelerator = prepare_accelerator(config, str(run_dir))
    if accelerator.num_processes != 1:
        raise ValueError("Use one process for an ablation run; launch separate configurations as separate jobs")
    pipeline = None
    try:
        pipeline = prepare_pipeline(config, accelerator, finetuning=False)
        if config.allow_tf32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
        for dataset in pending:
            data = resolved["datasets"][dataset]
            config.prompt = data["prompts"]
            config.item_idx = data["item_idx"]
            config.item_k = data["item_k"]
            directory = run_dir / dataset
            # Incomplete generation restarts from the first prompt with the same RNG streams.
            if (directory / "scores.jsonl").exists():
                raise ValueError(f"Images are incomplete but scores already exist in {directory}; use a fresh output_root")
            print(f"[Ablation] {resolved['experiment']} | {dataset} | generating", flush=True)
            if resolved.get("schema_version", 1) >= 4:
                # Same batch size, continuous RNG stream and precision context as the metric CLI.
                generate_metric_images(config, accelerator, pipeline, directory,
                                       samples_per_prompt=resolved["samples_per_prompt"])
            else:
                # Schema 1/2 runs retain their original precision context when resumed.
                with accelerator.autocast(), torch.no_grad():
                    generate_metric_images(config, accelerator, pipeline, directory,
                                           samples_per_prompt=resolved["samples_per_prompt"])
            manifest = read_json(directory / "generation.json")
            manifest.update({"run_signature": resolved["signature"], "experiment": resolved["experiment"],
                             "mask": resolved["mask"]})
            write_json(directory / "generation.json", manifest)
    finally:
        del pipeline
        accelerator.free_memory()
        release_memory()


def make_evaluator(metric, resolved):
    options = metric_options(resolved["pipeline_config"])
    device = options["device"]
    if device == "auto":
        device = f"cuda:{resolved['pipeline_config'].get('dev_id', 0)}" if torch.cuda.is_available() else "cpu"
    if metric == "clip":
        from metrics.clip_score import CLIPScoreEvaluator

        return CLIPScoreEvaluator(device=device, batch_size=32, model_id=options["clip_model"])
    from metrics.qwen_score import QwenScoreEvaluator

    return QwenScoreEvaluator(device=device, model_id=options["qwen_model"])


def score(resolved, run_dir):
    for dataset in resolved["datasets"]:
        if not generation_complete(run_dir / dataset, resolved, dataset):
            raise ValueError(f"Generate the complete image set before scoring: {run_dir / dataset}")
    for metric in ("clip", "qwen"):
        evaluator = None
        try:
            for dataset, data in resolved["datasets"].items():
                directory = run_dir / dataset
                path = directory / "scores.jsonl"
                completed = read_scores(path, resolved, dataset)[metric]
                count = len(data["prompts"]) * resolved["samples_per_prompt"]
                pending = [index for index in range(count) if index not in completed]
                if pending and evaluator is None:
                    evaluator = make_evaluator(metric, resolved)
                batch_size = getattr(evaluator, "batch_size", 1)
                for start in range(0, len(pending), batch_size):
                    indices = pending[start:start + batch_size]
                    images = []
                    try:
                        for index in indices:
                            with Image.open(directory / f"{index:05}_AsynDM.png") as image:
                                images.append(image.convert("RGB"))
                        prompts = [data["prompts"][index % len(data["prompts"])] for index in indices]
                        values = evaluator.evaluate_scores(images, prompts)
                        append_scores(path, resolved, dataset, metric, indices, values)
                    finally:
                        for image in images:
                            image.close()
                rows = write_summary(run_dir, resolved)
                row = next(row for row in rows if row["dataset"] == dataset)
                print(f"[Ablation] {resolved['experiment']} | {dataset} | {metric.upper()}={row[metric]:.6f}", flush=True)
        finally:
            del evaluator
            release_memory()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inference-only experiments with dynamic attention masks")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Experiment JSON; all relative paths are relative to this file")
    source.add_argument("--run-dir", type=Path, help="Existing run with a frozen resolved_config.json")
    parser.add_argument("--stage", choices=("all", "generate", "score", "report"), default="all",
                        help="all: generate and score (default); generate: images only; "
                             "score: evaluate saved images; report: rebuild summaries from saved scores")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the resolved setup without loading models or writing files")
    args = parser.parse_args(argv)
    if args.config is not None:
        resolved, run_dir = resolve_experiment(args.config)
    else:
        run_dir = args.run_dir.resolve()
        resolved = load_run(run_dir, load_items=args.stage in ("all", "generate"))
    print(f"Experiment: {resolved['experiment']}\nResults: {run_dir}", flush=True)
    print(f"Datasets: {', '.join(resolved['datasets'])}; samples per prompt: {resolved['samples_per_prompt']}", flush=True)
    if args.dry_run:
        print(json.dumps({"mask": resolved["mask"], "inference": resolved["pipeline_config"]["sample"],
                          "checkpoint": resolved["checkpoint"]}, indent=2))
        return run_dir
    with run_lock(run_dir):
        prepare_run(run_dir, resolved)
        status_path = run_dir / "status.json"
        write_json(status_path, {"stage": args.stage, "status": "running"})
        try:
            if args.stage in ("all", "generate"):
                generate(resolved, run_dir)
            if args.stage in ("all", "score"):
                score(resolved, run_dir)
            write_summary(run_dir, resolved)
        except BaseException as error:
            write_json(status_path, {"stage": args.stage, "status": "failed", "error": str(error)})
            raise
        write_json(status_path, {"stage": args.stage, "status": "complete"})
    print(f"[Ablation] Results saved in {run_dir}", flush=True)
    return run_dir


if __name__ == "__main__":
    main()
