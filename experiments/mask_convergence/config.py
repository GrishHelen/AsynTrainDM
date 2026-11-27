import math
import re
from pathlib import Path

from experiments.mask_ablation.config import load_prompt_sets, local_path, metric_options, model_reference
from experiments.mask_ablation.storage import read_json
from experiments.mask_replay.config import check_keys, identity, load_run, positive_int, prepare_run
from metrics.gen_images import apply_attention_grid_options, get_samples_per_prompt, json_to_configdict


METHODS = ("rmbg", "last_attention", "rmbg_intersection", "last_attention_intersection")


def mask_source(method):
    if method not in METHODS:
        raise ValueError(f"Unknown mask method: {method}")
    return method.removesuffix("_intersection")


def resolve_experiment(path, overrides=None):
    path = Path(path).resolve()
    requested = read_json(path)
    requested.update(overrides or {})
    check_keys(requested, ("model_config", "checkpoint", "pretrained_model", "output_root", "datasets",
                           "samples_per_prompt", "seed", "inference", "metrics", "rmbg", "methods",
                           "steps_per_pass", "bootstrap_steps", "max_passes", "prompts_per_dataset",
                           "stopping", "save_image_passes", "verify_repeat", "parallel"), "experiment")
    source = local_path(requested["model_config"], path.parent)
    if source.is_dir():
        source /= "config.json"
    pipeline = json_to_configdict(str(source))
    if not pipeline.sample.cfg:
        raise ValueError("Attention extraction requires sample.cfg=true")
    if "checkpoint" not in requested:
        raise ValueError("checkpoint is required; null selects the base model")
    checkpoint = requested["checkpoint"]
    if checkpoint is not None:
        checkpoint = str(local_path(checkpoint, path.parent))
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
    pipeline.pretrained.model = model_reference(requested.get("pretrained_model", pipeline.pretrained.model),
                                                path.parent if "pretrained_model" in requested else source.parent)
    inference = requested.get("inference", {})
    check_keys(inference, ("eta", "guidance_scale", "item_k", "mask_thr", "mixed_precision", "dev_id",
                           "attn_mask_threshold_type"), "inference")
    mode = inference.get("attn_mask_threshold_type", "optim")
    if mode not in ("mean", "optim"):
        raise ValueError("Use mean or optim attention masks")
    apply_attention_grid_options(pipeline, save_attn_grids=False, attn_grid_every=5, attn_grid_cell_size=160,
                                 mask_thr=inference.get("mask_thr", 1.0), attn_mask_threshold_type=mode)
    for key, value in inference.items():
        if key in ("mixed_precision", "mask_thr", "dev_id"):
            pipeline[key] = value
        else:
            pipeline.sample[key] = value
    pipeline.sample.item_k = inference.get("item_k", pipeline.finetune.get("item_k", .7))
    for name, value in (("item_k", pipeline.sample.item_k), ("eta", pipeline.sample.eta),
                        ("mask_thr", pipeline.mask_thr), ("guidance_scale", pipeline.sample.guidance_scale)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if pipeline.sample.item_k > 1 or pipeline.mixed_precision not in ("no", "fp16", "bf16"):
        raise ValueError("Invalid item_k or mixed_precision")
    steps = requested.get("steps_per_pass", [25, 50])
    if not isinstance(steps, list) or not steps or len(set(steps)) != len(steps):
        raise ValueError("steps_per_pass must be a nonempty list of unique positive integers")
    steps = sorted(positive_int(n, "steps_per_pass") for n in steps)
    maximum = positive_int(requested.get("max_passes", 30), "max_passes")
    bootstrap = positive_int(requested.get("bootstrap_steps", 50), "bootstrap_steps")
    methods = requested.get("methods", ["rmbg", "last_attention"])
    if (not isinstance(methods, list) or not methods or len(set(methods)) != len(methods)
            or any(m not in METHODS for m in methods)):
        raise ValueError(f"methods must contain unique entries from {METHODS}")
    stopping = {"min_iou": .99, "max_changed_fraction": .001, "patience": 5, "exact_patience": 2,
                **requested.get("stopping", {})}
    check_keys(stopping, ("min_iou", "max_changed_fraction", "patience", "exact_patience"), "stopping")
    for key in ("patience", "exact_patience"):
        positive_int(stopping[key], key)
    for key in ("min_iou", "max_changed_fraction"):
        value = stopping[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    verify = requested.get("verify_repeat", True)
    if not isinstance(verify, bool):
        raise ValueError("verify_repeat must be boolean")
    snapshots = requested.get("save_image_passes", [1, 2, 5, 10, 20, 30])
    if not isinstance(snapshots, list):
        raise ValueError("save_image_passes must be a list of positive integers")
    snapshots = sorted({positive_int(i, "save_image_passes") for i in snapshots})
    snapshots = [i for i in snapshots if i <= maximum]
    limit = requested.get("prompts_per_dataset", 4)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("prompts_per_dataset must be nonnegative; 0 selects all prompts")
    names = requested.get("datasets", ["animal", "drawbench", "coyo_test"])
    if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
        raise ValueError("datasets must be a nonempty list of prompt-set names")
    datasets = load_prompt_sets(names)
    for name, data in datasets.items():
        size = len(data["prompts"])
        count = min(limit, size) if limit else size
        indices = [round(i * (size - 1) / (count - 1)) for i in range(count)] if count > 1 else [0]
        if not size or any(not data["item_idx"][i] for i in indices):
            raise ValueError(f"Prompts must have annotated objects: {name}")
        datasets[name] = {key: [data[key][i] for i in indices] for key in ("prompts", "item_idx", "item_k")}
        datasets[name].update(source_indices=indices, source_size=size)
    seed = requested.get("seed", pipeline.seed)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    metrics = requested.get("metrics", {})
    check_keys(metrics, ("clip_model", "qwen_model", "device"), "metrics")
    for key, value in {**metric_options(pipeline), **metrics}.items():
        pipeline.logging[f"metrics_{key}"] = (value if key == "device" else model_reference(
            value, path.parent if key in metrics else source.parent))
    rmbg = {"model": "briaai/RMBG-2.0", "device": "auto", **requested.get("rmbg", {})}
    check_keys(rmbg, ("model", "device"), "rmbg")
    if any(mask_source(method) == "rmbg" for method in methods):
        rmbg["model"] = model_reference(rmbg["model"], path.parent)
    pipeline.sample.finetuned_model = checkpoint
    pipeline.sample.mask_ablation = None
    pipeline.sample.batch_size = pipeline.sample.num_batches_per_epoch = 1
    pipeline.sample.num_steps = bootstrap
    pipeline.static_mask = pipeline.begin_index = 0
    pipeline.generate_dm = pipeline.generate_dm_concave = False
    pipeline.prompt_file = pipeline.item_idx_file = ""
    pipeline.seed = seed
    resolved = {"schema_version": 1, "experiment": "mask_convergence", "checkpoint": checkpoint,
                "seed": seed, "rng_mode": "source_prompt_plus_round_v1", "datasets": datasets,
                "samples_per_prompt": get_samples_per_prompt({}, requested.get("samples_per_prompt", 2)),
                "pipeline_config": pipeline.to_dict(), "rmbg": rmbg, "methods": methods,
                "steps_per_pass": steps, "bootstrap_steps": bootstrap, "max_passes": maximum,
                "stopping": stopping, "save_image_passes": snapshots, "verify_repeat": verify}
    resolved["signature"] = identity(resolved)
    label = "base" if checkpoint is None else (pipeline.get("exp_name") or Path(checkpoint).stem)
    label = re.sub(r"[^\w.-]+", "_", str(label)).strip("._")[:60] or "model"
    root = local_path(requested.get("output_root", "../../../../results/mask_convergence"), path.parent)
    suffix = "_intersection" if any(m.endswith("_intersection") for m in methods) else ""
    return resolved, root / label / f"steps_{'_'.join(map(str, steps))}_maxpasses_{maximum}_{mode}{suffix}"


def samples(resolved):
    for dataset, data in resolved["datasets"].items():
        for sample in range(resolved["samples_per_prompt"]):
            for prompt, text in enumerate(data["prompts"]):
                yield {"dataset": dataset, "index": sample * len(data["prompts"]) + prompt,
                       "prompt_index": prompt, "sample_index": sample, "prompt": text,
                       "seed": (resolved["seed"] + data["source_indices"][prompt] + sample * data["source_size"]) % 2 ** 32}


def chain_directory(run_dir, sample, steps, method):
    return Path(run_dir) / f"steps_{steps}" / method / sample["dataset"] / f"{sample['index']:05}"
