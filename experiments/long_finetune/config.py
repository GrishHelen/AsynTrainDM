import json
import math
from pathlib import Path


DEFAULTS = {
    "name": "coyo_30k_asyndm_optim_long", "output_root": "../results/long_finetune",
    "dataset": "/home/ergrishina_2/Diploma/coyo_30k_bg", "pretrained_model": None,
    "mode": "asyndm", "epochs": 50, "batch_size": 2, "global_batch_size": 160,
    "lr": 2e-6, "lora_rank": 32, "lora_alpha": 64, "seed": 1234,
    "mixed_precision": "no", "datasets": ["animal", "drawbench", "coyo_test"],
    "samples_per_prompt": 4, "mask_type": "optim", "item_k": .7, "sample_item_k": .7,
    "mask_source": "attention", "items_file": "config/prompt/coyo_30k_item.json",
    "clip_model": "openai/clip-vit-large-patch14",
    "qwen_model": "Qwen/Qwen2.5-VL-7B-Instruct", "metrics_device": "auto",
    "qwen_max_gpu_memory_gib": None, "qwen_max_cpu_memory_gib": 48,
    "score_batch_size": 8, "ltg_loc": .5, "ltg_scale": 1., "ltg_std": .6,
    "ltg_block_size": 1,
}


def accumulation_steps(global_batch, local_batch, world_size):
    divisor = local_batch * world_size
    if global_batch < divisor or global_batch % divisor:
        raise ValueError(
            f"global_batch_size={global_batch} must be divisible by "
            f"batch_size * GPU count = {local_batch} * {world_size} = {divisor}"
        )
    return global_batch // divisor


def load_settings(path, overrides=None):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})
    unknown = set(values) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
    settings = {**DEFAULTS, **values}
    if "sample_item_k" not in values:
        settings["sample_item_k"] = settings["item_k"]
    for key in ("epochs", "batch_size", "global_batch_size", "samples_per_prompt",
                "lora_rank", "lora_alpha", "score_batch_size", "ltg_block_size"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lr", "item_k", "ltg_loc", "ltg_scale", "ltg_std"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    if settings["lr"] <= 0 or not 0 <= settings["item_k"] <= 1:
        raise ValueError("lr must be positive and item_k must be in [0, 1]")
    sample_k = settings["sample_item_k"]
    if sample_k is not None and (
        isinstance(sample_k, bool) or not isinstance(sample_k, (float, int))
        or not math.isfinite(sample_k) or not 0 <= sample_k <= 1
    ):
        raise ValueError("sample_item_k must be null (prompt annotations) or a number in [0, 1]")
    for key in ("qwen_max_gpu_memory_gib", "qwen_max_cpu_memory_gib"):
        value = settings[key]
        if value is None and key == "qwen_max_gpu_memory_gib":
            continue
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive")
    if settings["ltg_scale"] < 0 or settings["ltg_std"] < 0 or 64 % settings["ltg_block_size"]:
        raise ValueError("Invalid LTG parameters")
    for key, choices in {
        "mode": ("sync", "asyndm", "ltg", "masked_ltg"), "mixed_precision": ("no", "fp16", "bf16"),
        "mask_source": ("attention", "dataset"), "mask_type": ("mean", "robust", "optim"),
        "metrics_device": ("auto", "cpu"),
    }.items():
        if settings[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    names = settings["datasets"]
    if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
        raise ValueError("datasets must be a nonempty list of prompt sets")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate validation datasets")
    if not settings["name"] or Path(settings["name"]).name != settings["name"] or settings["name"] in (".", ".."):
        raise ValueError("name must be a single directory name")
    seed = settings["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    return settings


def pipeline_config(settings, world_size):
    from config.config import get_default_config
    from finetuning.metrics import get_metrics_datasets
    from finetuning.utils import FinetuneType, FinetuneTsType

    config = get_default_config()
    config.exp_name = settings["name"]
    config.save_path = settings["output_root"]
    config.seed = settings["seed"]
    config.mixed_precision = settings["mixed_precision"]
    if settings["pretrained_model"]:
        config.pretrained.model = settings["pretrained_model"]
    ft = config.finetune
    ft.dataset_dir = settings["dataset"]
    ft.n_epochs = settings["epochs"]
    ft.batch_size = settings["batch_size"]
    ft.grad_accumulation_steps = accumulation_steps(settings["global_batch_size"], ft.batch_size, world_size)
    ft.lr = settings["lr"]
    ft.lora_rank, ft.lora_alpha = settings["lora_rank"], settings["lora_alpha"]
    uses_object_masks = settings["mode"] in ("asyndm", "masked_ltg")
    ft.type = FinetuneType.AsynDM if uses_object_masks else FinetuneType.Asyn
    ft.ts_type = FinetuneTsType.CONST
    ft.use_ltg = settings["mode"] in ("ltg", "masked_ltg")
    ft.ltg.scope = "objects" if settings["mode"] == "masked_ltg" else "all"
    ft.mask_source = settings["mask_source"]
    ft.use_masks = uses_object_masks and ft.mask_source == "dataset"
    ft.item_idx_file = settings["items_file"]
    ft.attn_mask_threshold_type = settings["mask_type"]
    ft.item_k = settings["item_k"]
    for key in ("loc", "scale", "std", "block_size"):
        ft.ltg[key] = settings[f"ltg_{key}"]
    config.sample.attn_mask_threshold_type = settings["mask_type"]
    config.sample.item_k = settings["sample_item_k"]
    config.logging.metrics_epoch = 1
    config.logging.metrics_datasets = settings["datasets"]
    config.logging.metrics_samples_per_prompt = settings["samples_per_prompt"]
    config.logging.metrics_clip_model = settings["clip_model"]
    config.logging.metrics_qwen_model = settings["qwen_model"]
    config.logging.metrics_qwen_max_gpu_memory_gib = settings["qwen_max_gpu_memory_gib"]
    config.logging.metrics_qwen_max_cpu_memory_gib = settings["qwen_max_cpu_memory_gib"]
    config.logging.metrics_device = settings["metrics_device"]
    config.logging.metrics_datasets = get_metrics_datasets(config)
    return config
