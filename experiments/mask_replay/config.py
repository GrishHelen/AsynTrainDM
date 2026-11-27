import copy
import math
import re
from pathlib import Path

from metrics.gen_images import apply_attention_grid_options, get_samples_per_prompt, json_to_configdict
from experiments.mask_ablation.config import (
    digest, load_prompt_sets, local_path, metric_options, model_reference,
)
from experiments.mask_ablation.storage import read_json, write_json


VARIANTS = ("original", "rmbg", "last_attention")


def replay_chain(resolved, method):
    return [method] + [f"{method}_replay_{index}"
                       for index in range(2, resolved.get("num_replays", 1) + 1)]


def check_keys(value, allowed, name):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"Invalid {name}; allowed keys: {', '.join(allowed)}")


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def identity(resolved):
    saved = {key: value for key, value in resolved.items() if key != "signature"}
    return digest(saved)


def resolve_experiment(path, overrides=None):
    path = Path(path).resolve()
    requested = read_json(path)
    for key, value in (overrides or {}).items():
        if key in ("inference", "visualization"):
            requested[key] = {**requested.get(key, {}), **value}
        else:
            requested[key] = value
    check_keys(requested, ("model_config", "checkpoint", "pretrained_model", "output_root", "datasets",
                           "seed", "samples_per_prompt", "inference", "metrics", "rmbg", "visualization",
                           "compare_budget", "replay_methods", "num_replays"), "config")
    num_replays = positive_int(requested.get("num_replays", 1), "num_replays")
    methods = requested.get("replay_methods", list(VARIANTS[1:]))
    if (not isinstance(methods, list) or not methods or any(m not in VARIANTS[1:] for m in methods)
            or len(set(methods)) != len(methods)):
        raise ValueError("replay_methods must contain unique rmbg and/or last_attention entries")
    compare_budget = requested.get("compare_budget", False)
    if not isinstance(compare_budget, bool):
        raise ValueError("compare_budget must be boolean")
    if "checkpoint" not in requested:
        raise ValueError("checkpoint is required; use null for the base model")
    model_config = local_path(requested["model_config"], path.parent)
    if model_config.is_dir():
        model_config /= "config.json"
    pipeline = json_to_configdict(str(model_config))
    if not pipeline.sample.cfg:
        raise ValueError("The attention extraction requires sample.cfg=true")
    checkpoint = requested["checkpoint"]
    if checkpoint is not None:
        checkpoint = str(local_path(checkpoint, path.parent))
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
    pipeline.pretrained.model = model_reference(
        requested.get("pretrained_model", pipeline.pretrained.model),
        path.parent if "pretrained_model" in requested else model_config.parent,
    )
    overrides = requested.get("inference", {})
    check_keys(overrides, ("num_steps", "eta", "guidance_scale", "item_k", "mask_thr", "mixed_precision", "dev_id",
                          "attn_mask_threshold_type"), "inference")
    mask_type = overrides.get("attn_mask_threshold_type", "mean")
    if mask_type not in ("mean", "optim"):
        raise ValueError("inference.attn_mask_threshold_type must be 'mean' or 'optim'")
    apply_attention_grid_options(pipeline, save_attn_grids=False, attn_grid_every=5,
                                 attn_grid_cell_size=192, mask_thr=overrides.get("mask_thr", 1.0),
                                 attn_mask_threshold_type=mask_type)
    for key, value in overrides.items():
        if key in ("mixed_precision", "mask_thr", "dev_id"):
            pipeline[key] = value
        else:
            pipeline.sample[key] = value
    # A union foreground mask has no per-object schedule priorities.
    pipeline.sample.item_k = overrides.get("item_k", pipeline.finetune.get("item_k", 0.7))
    for key, value in (("item_k", pipeline.sample.item_k), ("eta", pipeline.sample.eta),
                       ("mask_thr", pipeline.mask_thr), ("guidance_scale", pipeline.sample.guidance_scale)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if pipeline.sample.item_k > 1:
        raise ValueError("item_k must be in [0, 1]")
    positive_int(pipeline.sample.num_steps, "num_steps")
    if pipeline.mixed_precision not in ("no", "fp16", "bf16"):
        raise ValueError("mixed_precision must be no, fp16 or bf16")
    seed = requested.get("seed", pipeline.seed)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    names = requested.get("datasets", ["animal", "drawbench", "coyo_test"])
    if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
        raise ValueError("datasets must be a nonempty list of prompt set names")
    datasets = load_prompt_sets(names)
    for name, data in datasets.items():
        if any(not indices for indices in data["item_idx"]):
            raise ValueError(f"All prompts need at least one annotated object: {name}")
    metrics = requested.get("metrics", {})
    check_keys(metrics, ("clip_model", "qwen_model", "device"), "metrics")
    options = {**metric_options(pipeline), **metrics}
    for key in ("clip_model", "qwen_model"):
        pipeline.logging[f"metrics_{key}"] = model_reference(
            options[key], path.parent if key in metrics else model_config.parent)
    pipeline.logging.metrics_device = options["device"]
    rmbg = {"model": "briaai/RMBG-2.0", "device": "auto", **requested.get("rmbg", {})}
    check_keys(rmbg, ("model", "device"), "rmbg")
    if "rmbg" in methods:
        rmbg["model"] = model_reference(rmbg["model"], path.parent)
    visual = {"enabled": True, "every": 5, "cell_size": 160,
              **requested.get("visualization", {})}
    check_keys(visual, ("enabled", "every", "cell_size", "save_tensors"), "visualization")
    for key in ("enabled", "save_tensors"):
        if key in visual and not isinstance(visual[key], bool):
            raise ValueError(f"visualization.{key} must be boolean")
    # Accept old input configs; numerical diagnostics are no longer saved.
    visual.pop("save_tensors", None)
    for key in ("every", "cell_size"):
        positive_int(visual[key], f"visualization.{key}")
    if visual["cell_size"] < 64:
        raise ValueError("visualization.cell_size must be at least 64")
    pipeline.sample.finetuned_model = checkpoint
    pipeline.sample.mask_ablation = None
    pipeline.sample.batch_size = 1
    pipeline.sample.num_batches_per_epoch = 1
    pipeline.generate_dm = pipeline.generate_dm_concave = False
    pipeline.static_mask = 0
    pipeline.seed = seed
    pipeline.begin_index = 0
    pipeline.prompt_file = pipeline.item_idx_file = ""
    resolved = {
        "schema_version": 1, "experiment": "mask_replay", "checkpoint": checkpoint,
        "seed": seed, "samples_per_prompt": get_samples_per_prompt({}, requested.get("samples_per_prompt", 4)),
        "datasets": datasets, "pipeline_config": pipeline.to_dict(), "rmbg": rmbg,
        "visualization": visual, "variants": ["original"],
    }
    # Preserve historical signatures when the default is unchanged.
    if num_replays != 1:
        resolved["num_replays"] = num_replays
    for method in VARIANTS[1:]:
        if method in methods:
            resolved["variants"].extend(replay_chain(resolved, method))
    if compare_budget:
        resolved["budget_steps"] = (num_replays + 1) * pipeline.sample.num_steps
        resolved["variants"].append("original_budget")
    resolved["signature"] = identity(resolved)
    label = "base" if checkpoint is None else (pipeline.get("exp_name") or Path(checkpoint).stem)
    label = re.sub(r"[^\w.-]+", "_", str(label)).strip("._")[:60] or "model"
    output = local_path(requested.get("output_root", "../../../../results/mask_replay"), path.parent)
    run_name = f"steps_{pipeline.sample.num_steps}_replays_{num_replays}_{mask_type}"
    if compare_budget:
        run_name += "_budget"
    return resolved, output / label / run_name


def prepare_run(run_dir, resolved):
    path = run_dir / "resolved_config.json"
    saved = {**resolved, "datasets": list(resolved["datasets"])}
    if path.exists():
        if saved != read_json(path) or resolved["datasets"] != read_json(run_dir / "prompt_sets.json"):
            raise ValueError(
                f"Different settings already exist in {run_dir}. Choose another output_root "
                "for a new experiment, or use --run-dir to resume the saved settings."
            )
    else:
        write_json(run_dir / "prompt_sets.json", resolved["datasets"])
        write_json(path, saved)


def load_run(run_dir):
    resolved = read_json(run_dir / "resolved_config.json")
    datasets = read_json(run_dir / "prompt_sets.json")
    if list(datasets) != resolved["datasets"]:
        raise ValueError("Saved prompt-set names do not match resolved_config.json")
    resolved["datasets"] = datasets
    if resolved["schema_version"] != 1 or identity(resolved) != resolved["signature"]:
        raise ValueError("Saved experiment or prompt sets were modified; create a new run")
    return resolved


def variant_config(resolved, variant):
    selected = {**resolved, "experiment": variant,
                "signature": digest({"run_signature": resolved["signature"], "variant": variant})}
    if variant == "original_budget":
        selected["pipeline_config"] = copy.deepcopy(resolved["pipeline_config"])
        selected["pipeline_config"]["sample"]["num_steps"] = resolved["budget_steps"]
    return selected


def variant_budget(resolved, variant):
    steps = resolved["pipeline_config"]["sample"]["num_steps"]
    replay_index = 0
    source = None
    segmentation_calls = 0
    if variant == "original_budget":
        steps = resolved["budget_steps"]
    elif variant != "original":
        for method in VARIANTS[1:]:
            chain = replay_chain(resolved, method)
            if variant in chain:
                replay_index = chain.index(variant) + 1
                source = "original" if replay_index == 1 else chain[replay_index - 2]
                segmentation_calls = replay_index if method == "rmbg" else 0
                break
        else:
            raise ValueError(f"Unknown replay variant: {variant}")
    passes = replay_index + 1
    return {"pass_steps": steps, "passes": passes, "total_unet_calls": steps * passes,
            "replay_index": replay_index, "mask_source_variant": source,
            "includes_segmentation": segmentation_calls > 0, "segmentation_calls": segmentation_calls}
