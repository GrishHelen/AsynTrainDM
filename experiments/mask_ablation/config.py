import copy
import hashlib
import json
import math
import re
from pathlib import Path

from metrics.gen_images import (
    apply_attention_grid_options, get_dataset_items, get_dataset_prompts, get_samples_per_prompt,
    json_to_configdict, resolve_config_path, resolve_dataset_type,
)

from .mask_pipeline import MASK_PARAMETERS, experiment_name, normalize_components


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOP_LEVEL_KEYS = {
    "model_config", "checkpoint", "pretrained_model", "output_root", "datasets",
    "samples_per_prompt", "seed", "mask", "inference", "metrics",
}
INFERENCE_KEYS = {
    "num_steps", "guidance_scale", "eta", "item_k", "mask_thr", "mixed_precision",
    "save_attn_grids", "attn_grid_every", "attn_grid_cell_size",
}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def metric_options(pipeline):
    logging = pipeline.get("logging", {})
    return {
        "clip_model": logging.get("metrics_clip_model", "openai/clip-vit-large-patch14"),
        "qwen_model": logging.get("metrics_qwen_model", "Qwen/Qwen2.5-VL-7B-Instruct"),
        "device": logging.get("metrics_device", "auto"),
    }


def compact_config(resolved):
    saved = {key: value for key, value in resolved.items()
             if key not in {"metrics", "source_hashes", "versions", "model_fingerprints"}}
    saved["datasets"] = list(resolved["datasets"])
    saved["pipeline_config"] = copy.deepcopy(resolved["pipeline_config"])
    # Read old runs without duplicating their separate evaluator configuration.
    if "metrics" in resolved:
        logging = saved["pipeline_config"].setdefault("logging", {})
        for key, value in resolved["metrics"].items():
            logging[f"metrics_{key}"] = value
    return saved


def load_prompt_sets(names):
    datasets = {}
    for name in dict.fromkeys(resolve_dataset_type(name) for name in names):
        prompts = get_dataset_prompts(name)
        if not prompts:
            raise ValueError(f"Empty prompt set: {name}")
        item_idx, item_k = get_dataset_items(name, prompts)
        datasets[name] = {"prompts": prompts, "item_idx": item_idx, "item_k": item_k}
    return datasets


def local_path(value, base):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def model_reference(value, base):
    if not isinstance(value, str) or not value:
        raise ValueError("Model references must be nonempty local paths or Hugging Face IDs")
    candidate = local_path(value, base)
    if candidate.exists():
        return str(candidate)
    if Path(value).is_absolute() or value.startswith((".", "~")):
        raise FileNotFoundError(candidate)
    return value


def _check_keys(value, allowed, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}")


def resolve_experiment(config_path):
    config_path = Path(config_path).resolve()
    requested = json.loads(config_path.read_text(encoding="utf-8"))
    _check_keys(requested, TOP_LEVEL_KEYS, "experiment")
    for required in ("model_config", "checkpoint", "datasets", "mask"):
        if required not in requested:
            raise ValueError(f"Missing {required!r}; checkpoint=null explicitly selects the base model")
    base = config_path.parent
    model_config_path = Path(resolve_config_path(str(local_path(requested["model_config"], base))))
    pipeline = json_to_configdict(str(model_config_path))
    if pipeline.get("static_mask", 0):
        raise ValueError("Only dynamic masks are supported; set static_mask=0 in the source model config")
    if not pipeline.sample.cfg:
        raise ValueError("This experiment uses the existing CFG-shaped attention extraction; sample.cfg must be true")
    components = normalize_components(requested["mask"])
    count = get_samples_per_prompt({}, requested.get("samples_per_prompt", 1))
    seed = requested.get("seed", pipeline.seed)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    checkpoint = requested["checkpoint"]
    if checkpoint is not None:
        checkpoint = str(local_path(checkpoint, base))
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
    if "pretrained_model" in requested:
        pipeline.pretrained.model = model_reference(requested["pretrained_model"], base)
    else:
        pipeline.pretrained.model = model_reference(pipeline.pretrained.model, model_config_path.parent)

    overrides = requested.get("inference", {})
    _check_keys(overrides, INFERENCE_KEYS, "inference")
    # Match metrics/gen_images.py CLI defaults, not stale values in a training config.
    apply_attention_grid_options(
        pipeline,
        save_attn_grids=overrides.get("save_attn_grids", False),
        attn_grid_every=overrides.get("attn_grid_every", 5),
        attn_grid_cell_size=overrides.get("attn_grid_cell_size", 192),
        mask_thr=overrides.get("mask_thr", 1.0),
        attn_mask_threshold_type="robust" if all(components.values()) else "mean",
    )
    for key, value in overrides.items():
        if key in {"mask_thr", "mixed_precision"}:
            pipeline[key] = value
        else:
            pipeline.sample[key] = value
    if pipeline.mixed_precision not in {"no", "fp16", "bf16"}:
        raise ValueError("mixed_precision must be no, fp16 or bf16")
    steps = pipeline.sample.num_steps
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("num_steps must be a positive integer")
    for key, value in (("mask_thr", pipeline.mask_thr), ("eta", pipeline.sample.eta),
                       ("guidance_scale", pipeline.sample.guidance_scale)):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if pipeline.sample.get("item_k") is not None and not 0 <= pipeline.sample.item_k <= 1:
        raise ValueError("item_k must be in [0, 1]")

    names = requested["datasets"]
    if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
        raise ValueError("datasets must be a nonempty list of prompt-set names")
    datasets = load_prompt_sets(names)

    metric_overrides = requested.get("metrics", {})
    _check_keys(metric_overrides, {"clip_model", "qwen_model", "device"}, "metrics")
    options = {**metric_options(pipeline), **metric_overrides}
    if "logging" not in pipeline:
        pipeline.logging = {}
    for key in ("clip_model", "qwen_model"):
        pipeline.logging[f"metrics_{key}"] = model_reference(
            options[key], base if key in metric_overrides else model_config_path.parent,
        )
    pipeline.logging.metrics_device = options["device"]
    pipeline.sample.finetuned_model = checkpoint
    # The baseline uses the exact ordinary mean-mask branch, including its reduction order.
    pipeline.sample.mask_ablation = components if any(components.values()) else None
    pipeline.sample.batch_size = 1
    pipeline.sample.num_batches_per_epoch = 1
    pipeline.generate_dm = False
    pipeline.generate_dm_concave = False
    pipeline.static_mask = 0
    pipeline.seed = seed
    pipeline.begin_index = 0
    pipeline.prompt_file = ""
    pipeline.item_idx_file = ""
    resolved = {
        "schema_version": 4, "experiment": experiment_name(components), "mask": components,
        "mask_parameters": MASK_PARAMETERS, "checkpoint": checkpoint, "seed": seed,
        "samples_per_prompt": count, "datasets": datasets,
        "pipeline_config": pipeline.to_dict(),
    }
    resolved["signature"] = digest(compact_config(resolved))
    label = "base" if checkpoint is None else (pipeline.get("exp_name") or Path(checkpoint).stem)
    label = re.sub(r"[^\w.-]+", "_", str(label)).strip("._")[:40] or "model"
    output_root = local_path(requested.get("output_root", str(PROJECT_ROOT.parent / "results" / "mask_ablation")), base)
    run_name = f"steps_{steps}_samples_{count}_seed_{seed}"
    run_dir = output_root / label / resolved["experiment"] / run_name
    return resolved, run_dir




