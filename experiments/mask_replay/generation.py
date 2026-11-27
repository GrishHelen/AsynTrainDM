import gc
import time

import torch
import torch.nn.functional as F
from ml_collections import ConfigDict

from experiments.mask_ablation.storage import generation_complete, read_json, write_json
from sampling.asyn import generate_asyn, tensor_image_to_pil
from sampling.utils import item_word_labels, item_word_indices_to_token_groups
from utils.sampling import encode_prompts_list, prepare_encoded_prompts
from utils.utils import seed_everything

from .config import VARIANTS, replay_chain, variant_budget, variant_config
from .visualization import TraceRecorder, save_comparison, save_mask


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def replay_generator(generator, state):
    result = torch.Generator(device=generator.device)
    result.set_state(state)
    return result


def timed_call(device, function, *args, **kwargs):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = function(*args, **kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, time.perf_counter() - started


def sample_directory(run_dir, dataset, index):
    return run_dir / "diagnostics" / dataset / f"{index:05}"


def comparison_path(run_dir, dataset, index, *, existing=False):
    path = run_dir / "diagnostics" / dataset / "comparisons" / f"{index:05}.png"
    if existing and not path.is_file():
        legacy = sample_directory(run_dir, dataset, index) / "comparison.png"
        if legacy.is_file():
            return legacy
    return path


def sample_complete(run_dir, resolved, dataset, index):
    directory = sample_directory(run_dir, dataset, index)
    path = directory / "sample.json"
    if not path.exists():
        return False
    info = read_json(path)
    prompts = resolved["datasets"][dataset]["prompts"]
    expected = {
        "run_signature": resolved["signature"], "dataset": dataset, "image_index": index,
        "prompt_index": index % len(prompts), "sample_index": index // len(prompts),
        "prompt": prompts[index % len(prompts)], "initial_noise_equal": True, "replay_rng_state_equal": True,
    }
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Mismatched sample metadata: {path}")
    if "budget_steps" in resolved and info.get("budget_initial_noise_equal") is not True:
        raise ValueError(f"Missing budget-control noise check: {path}")
    required = [comparison_path(run_dir, dataset, index, existing=True)]
    if "rmbg" in resolved["variants"]:
        required.extend(directory / f"{variant}_native.png" for variant in replay_chain(resolved, "rmbg"))
    if resolved.get("num_replays", 1) > 1:
        sources = {variant: variant_budget(resolved, variant)["mask_source_variant"]
                   for variant in resolved["variants"] if variant not in ("original", "original_budget")}
        if info.get("replay_sources") != sources:
            raise ValueError(f"Mismatched replay chain: {path}")
    for variant in resolved["variants"]:
        required.append(run_dir / variant / dataset / f"{index:05}_AsynDM.png")
        if resolved["visualization"]["enabled"]:
            required.append(directory / f"{variant}_trace.png")
    return info.get("complete") is True and all(path.is_file() for path in required)


def complete_dataset(run_dir, resolved, dataset):
    count = len(resolved["datasets"][dataset]["prompts"]) * resolved["samples_per_prompt"]
    return (all(generation_complete(run_dir / variant / dataset, variant_config(resolved, variant), dataset)
                for variant in resolved["variants"])
            and all(sample_complete(run_dir, resolved, dataset, index) for index in range(count)))


def manifest(resolved, dataset, variant, complete):
    return {
        "complete": complete, "run_signature": variant_config(resolved, variant)["signature"],
        "experiment": variant, "prompts": resolved["datasets"][dataset]["prompts"],
        "samples_per_prompt": resolved["samples_per_prompt"], "seed": resolved["seed"],
        "order": "round_major", "samplers": ["AsynDM"],
        "rng_mode": "baseline_continuous_stream_with_per_sample_replay",
        "mask_mode": (f"dynamic_{resolved['pipeline_config']['sample'].get('attn_mask_threshold_type', 'mean')}"
                      if variant in ("original", "original_budget") else "fixed_binary_foreground"),
        "attention_mask_type": resolved["pipeline_config"]["sample"].get("attn_mask_threshold_type", "mean"),
        **variant_budget(resolved, variant),
    }


@torch.no_grad()
def generate_dataset(resolved, run_dir, dataset, config, accelerator, pipeline, segmenter):
    data = resolved["datasets"][dataset]
    rounds = resolved["samples_per_prompt"]
    config.prompt = data["prompts"] * rounds
    config.item_idx = data["item_idx"] * rounds
    config.item_k = data["item_k"] * rounds
    seed_everything(config.seed)
    generator = torch.Generator(device=accelerator.device).manual_seed(config.seed)
    negative = encode_prompts_list(pipeline, accelerator.device, [""])
    budget_config = None
    if "budget_steps" in resolved:
        budget_config = ConfigDict(config.to_dict())
        budget_config.sample.num_steps = resolved["budget_steps"]
    for variant in resolved["variants"]:
        write_json(run_dir / variant / dataset / "generation.json", manifest(resolved, dataset, variant, False))
    for index, prompt in enumerate(config.prompt):
        directory = sample_directory(run_dir, dataset, index)
        embeds = prepare_encoded_prompts(config, accelerator, pipeline, prompt, negative)
        if sample_complete(run_dir, resolved, dataset, index):
            # Replay the actual random draws without depending on saved RNG tensors or dtype assumptions.
            print(f"[Replay] Restoring RNG stream: {dataset} | {index + 1}/{len(config.prompt)}", flush=True)
            generate_asyn(config, accelerator, pipeline, index, embeds,
                          img_save_dir=str(run_dir / "original" / dataset), prompt=prompt,
                          generators=[generator], save_images=False)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        print(f"[Replay] {dataset} | {index + 1}/{len(config.prompt)} | round {index // len(data['prompts']) + 1}", flush=True)
        token_groups = item_word_indices_to_token_groups(pipeline.tokenizer, prompt, config.item_idx[index])
        labels = item_word_labels(prompt, config.item_idx[index], token_groups)
        before = generator.get_state().clone()
        trace = TraceRecorder(config, pipeline, accelerator, prompt, labels, resolved["visualization"])
        original, original_seconds = timed_call(
            accelerator.device, generate_asyn, config, accelerator, pipeline, index, embeds,
            img_save_dir=str(run_dir / "original" / dataset), prompt=prompt,
            generators=[generator], step_callback=trace, return_details=True)
        after = generator.get_state().clone()
        trace.save(directory, "original")
        del trace
        images = {"original": tensor_image_to_pil(original["images"][0])}
        last = original["last_attention_masks"][0].bool().any(dim=0).float()
        masks = {"original": last}
        sampler_seconds = {"original": original_seconds}
        segmentation_seconds_by_pass = {}
        generation_seconds = {"original": original_seconds}
        replay_sources = {}
        for method in VARIANTS[1:]:
            if method not in resolved["variants"]:
                continue
            previous_name, previous_result = "original", original
            for variant in replay_chain(resolved, method):
                replay_sources[variant] = previous_name
                segmentation_seconds_by_pass[variant] = 0.0
                if method == "rmbg":
                    # Segment the PRECEDING image; match training's threshold/resize order.
                    devices = [torch.cuda.current_device()] if accelerator.device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices):
                        native_masks, segmentation_seconds_by_pass[variant] = timed_call(
                            accelerator.device, segmenter.predict_mask, [images[previous_name]])
                        native_mask = native_masks[0].cpu()
                    masks[variant] = F.interpolate(native_mask[None, None], (64, 64), mode="nearest")[0, 0]
                    save_mask(directory / f"{variant}_native.png", native_mask)
                else:
                    # Use new predictions, not the fixed mask that the preceding pass was given.
                    masks[variant] = previous_result["last_attention_masks"][0].bool().any(dim=0).float()
                replay = replay_generator(generator, before)
                trace = TraceRecorder(config, pipeline, accelerator, prompt, labels, resolved["visualization"])
                result, sampler_seconds[variant] = timed_call(
                    accelerator.device, generate_asyn, config, accelerator, pipeline, index, embeds,
                    img_save_dir=str(run_dir / variant / dataset), prompt=prompt,
                    generators=[replay], fixed_object_mask=masks[variant][None],
                    fixed_foreground_k=config.sample.item_k,
                    step_callback=trace, return_details=True)
                if not torch.equal(original["initial_noise"], result["initial_noise"]):
                    raise RuntimeError(f"{variant} did not use the original starting noise")
                if not torch.equal(after, replay.get_state()):
                    raise RuntimeError(f"{variant} consumed a different number of random draws")
                trace.save(directory, variant)
                images[variant] = tensor_image_to_pil(result["images"][0])
                generation_seconds[variant] = (generation_seconds[previous_name] + sampler_seconds[variant]
                                               + segmentation_seconds_by_pass[variant])
                previous_name, previous_result = variant, result
                del trace, result
            del previous_result
        if budget_config is not None:
            variant = "original_budget"
            replay = replay_generator(generator, before)
            trace = TraceRecorder(budget_config, pipeline, accelerator, prompt, labels, resolved["visualization"])
            result, sampler_seconds[variant] = timed_call(
                accelerator.device, generate_asyn, budget_config, accelerator, pipeline, index, embeds,
                img_save_dir=str(run_dir / variant / dataset), prompt=prompt,
                generators=[replay],
                step_callback=trace, return_details=True)
            if not torch.equal(original["initial_noise"], result["initial_noise"]):
                raise RuntimeError("Budget control did not use the original starting noise")
            masks[variant] = result["last_attention_masks"][0].bool().any(dim=0).float()
            trace.save(directory, variant)
            images[variant] = tensor_image_to_pil(result["images"][0])
            generation_seconds[variant] = sampler_seconds[variant]
            del trace, result
        if not torch.equal(after, generator.get_state()):
            raise RuntimeError("A comparison pass changed the original RNG stream")
        mask_type = config.sample.get("attn_mask_threshold_type", "mean")
        save_comparison(comparison_path(run_dir, dataset, index), prompt, images, masks, attention_mask_type=mask_type,
                        mask_sources=replay_sources)
        fractions = {name: float(mask.mean()) for name, mask in masks.items()}
        warnings = [f"{name}: empty/full mask" for name, value in fractions.items() if value in (0, 1)]
        for warning in warnings:
            print(f"[Replay] Warning: {dataset}/{index} {warning}", flush=True)
        write_json(directory / "sample.json", {
            "complete": True, "run_signature": resolved["signature"], "dataset": dataset,
            "image_index": index, "prompt_index": index % len(data["prompts"]),
            "sample_index": index // len(data["prompts"]), "prompt": prompt,
            "item_labels": labels, "foreground_k": config.sample.item_k,
            "attention_mask_type": mask_type,
            "initial_noise_equal": True, "replay_rng_state_equal": True,
            **({"budget_initial_noise_equal": True} if budget_config is not None else {}),
            "num_replays": resolved.get("num_replays", 1), "replay_sources": replay_sources,
            "sampler_seconds": sampler_seconds,
            "segmentation_seconds": sum(segmentation_seconds_by_pass.values()),
            "segmentation_seconds_by_pass": segmentation_seconds_by_pass,
            "generation_seconds": generation_seconds,
            "timing_scope": "Sampler incl. final VAE decode/PNG save and optional trace decoding; "
                            "RMBG added for rmbg. Excludes model loading, prompt encoding, diagnostic "
                            "grid saving and metric scoring. First sample may include warmup.",
            "foreground_fraction": fractions, "warnings": warnings,
            "original_mask_note": "Last predicted attention union; original and original_budget use "
                                  "their own dynamic masks, not these fixed masks.",
        })
        for image in images.values():
            image.close()
        del original
    for variant in resolved["variants"]:
        write_json(run_dir / variant / dataset / "generation.json", manifest(resolved, dataset, variant, True))


def generate(resolved, run_dir):
    pending = [dataset for dataset in resolved["datasets"] if not complete_dataset(run_dir, resolved, dataset)]
    if not pending:
        print("[Replay] All images and diagnostics are complete; generation skipped", flush=True)
        return
    for dataset in pending:
        if any((run_dir / variant / dataset / "scores.jsonl").exists() for variant in resolved["variants"]):
            raise ValueError(f"Incomplete generation with existing scores in {dataset}; use a new output_root")
    from utils.setup import prepare_accelerator, prepare_pipeline

    config = ConfigDict(resolved["pipeline_config"])
    if torch.cuda.is_available():
        torch.cuda.set_device(config.dev_id)
    accelerator = prepare_accelerator(config, str(run_dir))
    if accelerator.num_processes != 1:
        raise ValueError("Use one process per experiment, not distributed generation")
    pipeline = segmenter = None
    try:
        if "rmbg" in resolved["variants"]:
            from make_dataset.background_masking import BackgroundMasking

            rmbg_device = resolved["rmbg"]["device"]
            if rmbg_device == "auto":
                rmbg_device = str(accelerator.device)
            segmenter = BackgroundMasking(model_id=resolved["rmbg"]["model"], device=rmbg_device)
        pipeline = prepare_pipeline(config, accelerator, finetuning=False)
        pipeline.unet.eval()
        if pipeline.unet.config.sample_size != 64:
            raise ValueError("This AsynDM sampler requires a 64x64 latent grid (512x512 images)")
        if config.allow_tf32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
        for dataset in pending:
            generate_dataset(resolved, run_dir, dataset, config, accelerator, pipeline, segmenter)
    finally:
        del pipeline, segmenter
        accelerator.free_memory()
        release_memory()
