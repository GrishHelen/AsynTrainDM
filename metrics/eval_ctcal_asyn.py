"""Run AsynDM on the same CTCal adapter, prompts and noise seeds as a 4-image DM evaluation."""

import argparse
import csv
import gc
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Import first to set the same offline and SLURM environment as the DM run.
from metrics.eval_ctcal import adapter_info, evaluation_config, write_json
from metrics.compute_metrics import evaluate_prompt_samples, load_generation_info, load_images_from_path
from metrics.gen_images import dataset_image_folder_name, generate_metric_images


DATASETS = ("animal", "drawbench", "coyo_test")


def load_reference(directory):
    dm = directory / "eval_4img_legacy"
    reference = json.loads((dm / "metrics.json").read_text(encoding="utf-8"))
    model = reference["ctcal"]
    adapter = adapter_info(directory)
    if adapter["sha256"] != model["adapter"]["sha256"]:
        raise ValueError(f"LoRA differs from the one evaluated in {dm}")
    if not all(adapter["nonzero_up_matrices"].values()):
        raise ValueError("Expected both UNet and text encoder LoRA weights")
    manifests = {}
    for dataset in DATASETS:
        info = load_generation_info(dm / dataset)
        if not info or info.get("model_info") != model or info["samplers"] != ["DM"]:
            raise ValueError(f"Missing or mismatched DM reference in {dm / dataset}")
        if (info["rng_mode"] != "legacy" or info["samples_per_prompt"] != 4
                or info["round_seeds"] != [info["seed"] + i for i in range(4)]):
            raise ValueError(f"Expected four legacy seeds for {dataset}")
        manifests[dataset] = info
    return reference, manifests


def ready(folder, reference, model, mask):
    path = folder / "generation.json"
    if not path.exists():
        return False
    saved = json.loads(path.read_text(encoding="utf-8"))
    keys = ("prompts", "item_idx", "item_k", "sampling", "seed", "round_seeds",
            "samples_per_prompt", "rng_mode", "order")
    if (saved.get("model_info") != model or saved.get("samplers") != ["AsynDM"]
            or saved.get("attn_mask_threshold_type") != mask
            or any(saved.get(key) != reference[key] for key in keys)):
        raise ValueError(f"Different model or sampling protocol already in {folder}")
    return saved.get("complete") and all(
        (folder / f"{i:05}_AsynDM.png").is_file() for i in range(4 * len(reference["prompts"]))
    )


def generate(directory, output, mask, model, pending):
    import torch
    from utils.setup import prepare_accelerator, prepare_pipeline

    config = evaluation_config(model["evaluation_sd_model"])
    config.generate_dm = 0
    config.sample.attn_mask_threshold_type = mask
    accelerator = prepare_accelerator(config, str(output))
    if accelerator.num_processes != 1:
        raise ValueError("Run one process on one GPU")
    pipeline = prepare_pipeline(config, accelerator, finetuning=False, prepare_models=False)
    pipeline.load_lora_weights(str(directory / "lora"), weight_name="pytorch_lora_weights.safetensors",
                               local_files_only=True)
    pipeline.to(accelerator.device, dtype=torch.float32)
    for component in (pipeline.unet, pipeline.text_encoder, pipeline.vae):
        component.requires_grad_(False).eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    for folder, info in pending:
        config.seed = info["seed"]
        config.prompt, config.item_idx, config.item_k = info["prompts"], info["item_idx"], info["item_k"]
        for key in ("num_steps", "eta", "cfg", "guidance_scale", "item_k"):
            config.sample[key] = info["sampling"][key]
        print(f"[Generate] AsynDM {mask} {folder.name}", flush=True)
        generate_metric_images(config, accelerator, pipeline, str(folder), samples_per_prompt=4,
                               rng_mode="legacy", samplers=("AsynDM",), model_info=model)


def score(output, mask, model, reference, folders):
    from finetuning.metrics import make_metric_evaluator, release_metric_memory

    rows = {name: {"dataset": name, "sampler": "AsynDM", "inference_mask": mask,
                   "samples_per_prompt": 4, "rng_mode": "legacy"} for name in folders}
    result = {"experiment": reference["experiment"], "ctcal": model,
              "evaluators": reference["evaluators"], "results": list(rows.values())}
    for metric in ("clip", "qwen"):
        evaluator = make_metric_evaluator(metric, result["evaluators"], "cuda:0")
        try:
            for name, folder in folders.items():
                prompts = load_generation_info(folder)["prompts"]
                images = load_images_from_path(str(folder))["AsynDM"]
                try:
                    value, per_prompt = evaluate_prompt_samples(evaluator, images, prompts, 4)
                finally:
                    for image in images:
                        image.close()
                rows[name].update({metric: value, f"{metric}_per_prompt": per_prompt,
                                   "num_prompts": len(prompts)})
                write_json(output / "metrics.json", result)
                print(f"[Metrics] AsynDM {mask} {name} {metric}={value:.9f}", flush=True)
        finally:
            del evaluator
            release_metric_memory()

    headers = ["experiment", "sampler", "inference_mask"]
    values = [result["experiment"], "AsynDM", mask]
    for name in ("animal", "drawbench", "laion_val", "coyo_test"):
        for metric in ("clip", "qwen"):
            headers.append(f"{name.split('_')[0]} {metric}")
            values.append(rows.get(name, {}).get(metric, ""))
    with (output / "input_row.tsv").open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, delimiter="\t").writerows([headers, values])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctcal-dir", type=Path, required=True)
    parser.add_argument("--mask", choices=("mean", "optim"), required=True)
    parser.add_argument("--stage", choices=("all", "generate", "score", "check"), default="all")
    args = parser.parse_args()
    reference, manifests = load_reference(args.ctcal_dir)
    output = args.ctcal_dir / f"eval_4img_legacy_asyn_{args.mask}"
    folders = {d: output / dataset_image_folder_name(d, args.mask) for d in DATASETS}
    print(f"[Output] {output}", flush=True)
    if args.stage == "check":
        print("[DM] LoRA hash and reference manifests verified.",
              {d: 4 * len(m["prompts"]) for d, m in manifests.items()})
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Launch inside a cluster GPU job")
    model = reference["ctcal"].copy()
    versions = {p: importlib.metadata.version(p) for p in ("torch", "diffusers", "transformers", "peft")}
    if versions != model["evaluation_versions"]:
        print(f"[Warning] Versions differ from DM: {versions}", flush=True)
    model["evaluation_versions"] = versions
    pending = [(folder, manifests[d]) for d, folder in folders.items()
               if not ready(folder, manifests[d], model, args.mask)]
    if pending and args.stage != "score":
        output.mkdir(parents=True, exist_ok=True)
        generate(args.ctcal_dir, output, args.mask, model, pending)
        gc.collect()
        torch.cuda.empty_cache()
    if args.stage != "generate":
        for d, folder in folders.items():
            if not ready(folder, manifests[d], model, args.mask):
                raise ValueError(f"Incomplete AsynDM generation in {folder}. Run --stage all.")
        score(output, args.mask, model, reference, folders)


if __name__ == "__main__":
    main()
