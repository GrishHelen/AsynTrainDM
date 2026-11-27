from collections.abc import Mapping

import torch
import torch.nn.functional as F
from ml_collections import ConfigDict

from finetuning.attention_masks import (
    HYSTERESIS_GROWTH_STEPS, ROBUST_HIGH_SIGMA, ROBUST_LOW_SIGMA, ROBUST_SCALE_EPS,
    _close_small_holes, _grow_from_confident_seeds, _remove_small_islands,
    fuse_cross_attention_maps,
)


COMPONENTS = (
    "resize_before_threshold", "multiscale", "robust_threshold", "hysteresis",
    "local_filter", "opening", "closing",
)
COMPONENT_LABELS = {"resize_before_threshold": "resize"}
MASK_PARAMETERS = {
    "low_sigma": ROBUST_LOW_SIGMA, "high_sigma": ROBUST_HIGH_SIGMA,
    "scale_eps": ROBUST_SCALE_EPS, "growth_steps": HYSTERESIS_GROWTH_STEPS,
    "morphology_kernel": 3, "local_min_support": 3, "target_size": 64,
}


def normalize_components(components):
    if isinstance(components, ConfigDict):
        components = components.to_dict()
    if not isinstance(components, Mapping):
        raise ValueError("mask must be an object containing boolean component switches")
    unknown = set(components) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"Unknown mask components: {sorted(unknown)}")
    result = {}
    for name in COMPONENTS:
        value = components.get(name, False)
        if not isinstance(value, bool):
            raise ValueError(f"mask.{name} must be true or false")
        result[name] = value
    return result


def experiment_name(components):
    components = normalize_components(components)
    enabled = [name for name, value in components.items() if value]
    if not enabled:
        return "original"
    if len(enabled) == len(COMPONENTS):
        return "full_robust"
    return "+".join(COMPONENT_LABELS.get(name, name) for name in enabled)


def attention_layer_sizes(components):
    return (16, 32) if normalize_components(components)["multiscale"] else (16,)


def build_attention_masks(cross_masks, components, threshold_scale=1.0, target_size=64):
    components = normalize_components(components)
    sizes = attention_layer_sizes(components)
    if not isinstance(cross_masks, Mapping) or any(size not in cross_masks for size in sizes):
        raise ValueError(f"The mask experiment requires attention maps at sizes {sizes}")
    selected = {size: cross_masks[size] for size in sizes}
    # Fusion alone downsamples 32x32 to 16x16. Resizing to 64x64 is a separate switch.
    threshold_size = target_size if components["resize_before_threshold"] else 16
    maps = fuse_cross_attention_maps(selected, target_size=threshold_size)
    flat = maps.flatten(start_dim=-2)
    scale = float(threshold_scale)

    if components["robust_threshold"]:
        median = flat.median(dim=-1, keepdim=True).values
        mad = (flat - median).abs().median(dim=-1, keepdim=True).values
        robust_sigma = 1.4826 * mad
        standard_sigma = flat.std(dim=-1, keepdim=True, unbiased=False)
        sigma = torch.where(robust_sigma > ROBUST_SCALE_EPS, robust_sigma, standard_sigma).unsqueeze(-1)
        median = median.unsqueeze(-1)
        high = median + ROBUST_HIGH_SIGMA * scale * sigma
        low = median + ROBUST_LOW_SIGMA * scale * sigma
        informative = sigma > ROBUST_SCALE_EPS
        binary = ((maps >= high) & informative).to(maps.dtype)
    else:
        high = scale * maps.mean(dim=(-2, -1), keepdim=True)
        binary = (maps >= high).to(maps.dtype)
        if components["hysteresis"]:
            sigma = flat.std(dim=-1, keepdim=True, unbiased=False).unsqueeze(-1)
            # Keep the original mean-threshold seeds when testing hysteresis alone.
            low = high - (ROBUST_HIGH_SIGMA - ROBUST_LOW_SIGMA) * scale * sigma
            informative = sigma > ROBUST_SCALE_EPS
            binary = binary * informative.to(binary.dtype)

    if components["hysteresis"]:
        candidates = ((maps >= low) & informative).to(maps.dtype)
        binary = _grow_from_confident_seeds(binary, candidates)

    raw_maps = maps
    if threshold_size != target_size:
        raw_maps = F.interpolate(raw_maps, (target_size, target_size), mode="bilinear", align_corners=False)
        binary = F.interpolate(binary, (target_size, target_size), mode="nearest")
    if components["local_filter"]:
        support = F.avg_pool2d(binary, kernel_size=3, stride=1, padding=1) * 9.0
        binary = binary * (support >= 3.0).to(binary.dtype)
    if components["opening"]:
        binary = _remove_small_islands(binary)
    if components["closing"]:
        binary = _close_small_holes(binary)
    return raw_maps, (binary >= 0.5).to(binary.dtype)
