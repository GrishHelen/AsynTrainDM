"""Evaluate a Diffusers CTCal LoRA using the existing AsynDM 4-image protocol.

Uses sampling.base.generate_dm via generate_metric_images, and the existing
CLIP/Qwen evaluators. No CTCal training modules or Stanza resources are needed.
The DM sampler column identifies the sampling algorithm, not the model weights.
"""

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["USE_TF"] = "0"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = os.environ.get("SLURM_CPUS_PER_TASK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def adapter_info(directory):
    from safetensors.torch import load_file
    weights = directory / "lora" / "pytorch_lora_weights.safetensors"
    tensors = load_file(str(weights))
    active = {}
    for component in ("unet", "text_encoder"):
        selected = [t for k, t in tensors.items() if k.startswith(component + ".")]
        if not selected or not all(t.isfinite().all().item() for t in selected):
            raise ValueError(f"Missing or non-finite {component} adapter")
        up = [t for k, t in tensors.items() if k.startswith(component + ".")
              and ("lora_B" in k or ".up.weight" in k)]
        if not up:
            raise ValueError(f"Cannot identify {component} LoRA up matrices")
        active[component] = any(t.count_nonzero().item() for t in up)
    return {"path": str(weights.resolve()), "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "nonzero_up_matrices": active}


def evaluation_config(sd_model):
    from config.config import get_default_config
    config = get_default_config()
    config.pretrained.model = str(sd_model)
    config.mixed_precision = "no"
    config.allow_tf32 = True
    config.seed = 1234
    config.generate_dm, config.generate_dm_concave, config.static_mask = 1, 0, 0
    config.sample.num_steps, config.sample.eta, config.sample.guidance_scale = 50, 1.0, 5.0
    config.sample.cfg = True
    config.sample.finetuned_model = None  # CTCal uses load_lora_weights for BOTH components.
    config.sample.item_k = None
    config.sample.attn_mask_threshold_type = "mean"
    config.sample.save_attn_grids = False
    return config


def generate(config, directory, output, datasets, rng_mode, provenance):
    import torch
    from metrics.gen_images import configure_prompt_set, generate_metric_images
    from utils.setup import prepare_accelerator, prepare_pipeline

    accelerator = prepare_accelerator(config, str(output))
    if accelerator.num_processes != 1:
        raise ValueError("Use one GPU and python, not multi-process accelerate/torchrun")
    pipeline = prepare_pipeline(config, accelerator, finetuning=False, prepare_models=False)
    pipeline.load_lora_weights(str(directory / "lora"), weight_name="pytorch_lora_weights.safetensors",
                               local_files_only=True)
    pipeline.to(accelerator.device, dtype=torch.float32)
    for model in (pipeline.unet, pipeline.text_encoder, pipeline.vae):
        model.requires_grad_(False).eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    for dataset in datasets:
        configure_prompt_set(config, dataset)
        target = output / dataset
        manifest = target / "generation.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if saved.get("model_info") != provenance or saved.get("rng_mode") != rng_mode:
                raise ValueError(f"Different model/protocol already exists in {target}; use a new --output-dir")
            if (saved.get("complete") and saved.get("prompts") == list(config.prompt)
                    and saved.get("samples_per_prompt") == 4
                    and all((target / f"{i:05}_DM.png").exists() for i in range(4 * len(config.prompt)))):
                print(f"[Existing] {dataset}: complete", flush=True)
                continue
        generate_metric_images(config, accelerator, pipeline, str(target), samples_per_prompt=4,
                               rng_mode=rng_mode, samplers=("DM",), model_info=provenance)
    del pipeline, accelerator
    gc.collect()
    torch.cuda.empty_cache()


def score(args, output, provenance, experiment):
    from finetuning.metrics import make_metric_evaluator, release_metric_memory
    from metrics.compute_metrics import evaluate_prompt_samples, load_generation_info, load_images_from_path

    logging = {"metrics_clip_model": args.clip_model, "metrics_qwen_model": args.qwen_model,
               "metrics_qwen_max_gpu_memory_gib": args.qwen_gpu_memory,
               "metrics_qwen_max_cpu_memory_gib": 48}
    rows = {d: {"dataset": d, "sampler": "DM", "inference_mask": "n/a"} for d in args.datasets}
    result = {"experiment": experiment, "ctcal": provenance, "evaluators": logging,
              "results": list(rows.values())}
    for metric in ("clip", "qwen"):
        evaluator = make_metric_evaluator(metric, logging, "cuda:0")
        try:
            for dataset, row in rows.items():
                folder = output / dataset
                info = load_generation_info(folder)
                if not info or info.get("model_info") != provenance or info["samples_per_prompt"] != 4:
                    raise ValueError(f"Missing/mismatched CTCal generation in {folder}")
                if info["rng_mode"] != args.rng_mode or info["samplers"] != ["DM"]:
                    raise ValueError(f"Different evaluation protocol in {folder}")
                images = load_images_from_path(str(folder))["DM"]
                try:
                    value, per_prompt = evaluate_prompt_samples(evaluator, images, info["prompts"], 4)
                finally:
                    for image in images:
                        image.close()
                row.update({metric: value, f"{metric}_per_prompt": per_prompt,
                            "num_prompts": len(info["prompts"]), "samples_per_prompt": 4,
                            "rng_mode": info["rng_mode"]})
                write_json(output / "metrics.json", result)
                print(f"[Metrics] {dataset} DM {metric}={value:.9f}", flush=True)
        finally:
            del evaluator
            release_metric_memory()
    # First 11 columns of metrics_by_sampler_4img.xlsx/input, including empty LAION.
    headers = ["experiment", "sampler", "inference_mask"]
    values = [experiment, "DM", "n/a"]
    for column, dataset in (("animal", "animal"), ("drawbench", "drawbench"),
                            ("laion", "laion_val"), ("coyo", "coyo_test")):
        for metric in ("clip", "qwen"):
            headers.append(f"{column} {metric}")
            values.append(rows.get(dataset, {}).get(metric, ""))
    with (output / "input_row.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(headers)
        writer.writerow(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctcal-dir", type=Path, required=True)
    parser.add_argument("--sd-model", type=Path, help="Defaults to the local path recorded in CTCal run.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage", choices=("all", "generate", "score"), default="all")
    parser.add_argument("--rng-mode", choices=("legacy", "stream"), default="legacy")
    parser.add_argument("--datasets", nargs="+", default=["animal", "drawbench", "coyo_test"])
    parser.add_argument("--clip-model", default="/home/ergrishina_2/clip-vit-large-patch14")
    parser.add_argument("--qwen-model", default="/home/ergrishina_2/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--qwen-gpu-memory", type=float, default=10,
                        help="FP32 Qwen placement budget in GiB; remaining weights use CPU RAM")
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Launch inside a cluster GPU job")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    run = json.loads((args.ctcal_dir / "run.json").read_text(encoding="utf-8"))
    settings = run["identity"]["settings"]
    adapter = adapter_info(args.ctcal_dir)
    inactive = not adapter["nonzero_up_matrices"]["unet"]
    if inactive:
        print("[WARNING] UNet LoRA is zero: evaluating the old text-encoder-only run, not a complete CTCal run.", flush=True)
    experiment = f"CTCal_coyo{settings['num_samples']}_requested{run['requested_updates']}"
    if inactive:
        experiment += "_text_encoder_only"
    sd_model = args.sd_model or Path(settings["sd_model"])
    provenance = {"adapter": adapter, "training": run, "precision": "float32",
                  "evaluation_sd_model": str(sd_model), "evaluation_versions": {
        package: importlib.metadata.version(package) for package in ("torch", "diffusers", "transformers", "peft")}}
    output = args.output_dir or args.ctcal_dir / f"eval_4img_{args.rng_mode}"
    output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "generate"):
        if not sd_model.is_dir():
            raise FileNotFoundError(f"Local SD 2.1 directory does not exist: {sd_model}")
        generate(evaluation_config(sd_model), args.ctcal_dir, output, args.datasets, args.rng_mode, provenance)
    if args.stage in ("all", "score"):
        score(args, output, provenance, experiment)
    print(f"[Output] {output}", flush=True)


if __name__ == "__main__":
    main()
