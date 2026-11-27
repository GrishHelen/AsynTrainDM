from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ml_collections import ConfigDict

from experiments.mask_ablation.storage import read_json, write_json
from experiments.mask_replay.generation import release_memory, timed_call
from sampling.asyn import generate_asyn, tensor_image_to_pil
from utils.sampling import encode_prompts_list, prepare_encoded_prompts
from utils.utils import seed_everything

from .config import chain_directory, mask_source, samples
from .convergence import binary_mask, inspect_history


def save_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.tmp")
    image.save(temporary, format="PNG")
    temporary.replace(path)


def save_binary(path, mask):
    with Image.fromarray(binary_mask(mask).astype(np.uint8) * 255) as image:
        save_png(path, image)


def read_binary(path):
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"))
    if not np.isin(array, (0, 255)).all():
        raise ValueError(f"Nonbinary saved mask: {path}")
    return binary_mask(array == 255)


def load_chain(directory, resolved, sample, steps, method):
    path = directory / "chain.json"
    if not path.exists():
        return None
    info = read_json(path)
    expected = {**sample, "run_signature": resolved["signature"], "steps": steps, "method": method}
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Different settings or sample in {path}")
    count = len(info["records"])
    if info["passes"] != count or [row["pass"] for row in info["records"]] != list(range(1, count + 1)):
        raise ValueError(f"Invalid pass sequence: {path}")
    required = [directory / "masks" / f"{i:03}.png" for i in range(count + 1)]
    required += [directory / "images" / f"{i:03}.png" for i in info["image_passes"]]
    if method.endswith("_intersection"):
        required += [directory / "predicted_masks" / f"{i:03}.png" for i in range(1, count + 1)]
    if (count > resolved["max_passes"] or any(i < 1 or i > count for i in info["image_passes"])
            or (info["complete"] and (not count or count not in info["image_passes"]
                                      or info.get("stop_reason") not in ("stable_exact", "stable_approx", "max_passes")))):
        raise ValueError(f"Invalid completion metadata: {path}")
    if not all(file.is_file() for file in required):
        raise ValueError(f"A committed mask/image is missing in {directory}; restore it or use a new output_root")
    return info


def all_complete(resolved, run_dir, selected_samples=None):
    for sample in samples(resolved) if selected_samples is None else selected_samples:
        for steps in resolved["steps_per_pass"]:
            for method in resolved["methods"]:
                info = load_chain(chain_directory(run_dir, sample, steps, method), resolved, sample, steps, method)
                if info is None or not info["complete"]:
                    return False
    return True


def extract_mask(method, result, image, segmenter, device):
    if mask_source(method) == "last_attention":
        return binary_mask(result["last_attention_masks"][0].bool().any(dim=0).cpu().numpy())
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        native = segmenter.predict_mask([image])[0].cpu()
    # Same threshold-then-nearest-resize order as mask_replay and training.
    return binary_mask(F.interpolate(native[None, None], (64, 64), mode="nearest")[0, 0].numpy())


def update_mask(method, previous, predicted):
    mask_source(method)
    previous, predicted = binary_mask(previous), binary_mask(predicted)
    return previous & predicted if method.endswith("_intersection") else predicted


def run_pass(config, accelerator, pipeline, embeds, sample, steps, mask=None):
    config.sample.num_steps = steps
    seed_everything(sample["seed"])
    generator = torch.Generator(device=accelerator.device).manual_seed(sample["seed"])
    fixed = None if mask is None else torch.from_numpy(mask.astype(np.float32))[None]
    result, seconds = timed_call(
        accelerator.device, generate_asyn, config, accelerator, pipeline, 0, embeds,
        prompt=sample["prompt"], generators=[generator], fixed_object_mask=fixed,
        fixed_foreground_k=config.sample.item_k if fixed is not None else None,
        return_details=True, save_images=False)
    return result, generator.get_state().clone(), seconds


@torch.no_grad()
def generate_sample(resolved, run_dir, sample, config, accelerator, pipeline, segmenter, negative):
    pending = []
    for steps in resolved["steps_per_pass"]:
        for method in resolved["methods"]:
            directory = chain_directory(run_dir, sample, steps, method)
            info = load_chain(directory, resolved, sample, steps, method)
            if info is None or not info["complete"]:
                if (directory / "scores.json").exists():
                    raise ValueError(f"Cannot regenerate an incomplete scored chain: {directory}")
                pending.append((steps, method, directory, info))
    if not pending:
        return
    data = resolved["datasets"][sample["dataset"]]
    p = sample["prompt_index"]
    config.prompt = [sample["prompt"]]
    config.item_idx = [data["item_idx"][p]]
    config.item_k = [data["item_k"][p]]
    config.seed = sample["seed"]
    embeds = prepare_encoded_prompts(config, accelerator, pipeline, sample["prompt"], negative)
    bootstrap, bootstrap_rng, _ = run_pass(config, accelerator, pipeline, embeds, sample, resolved["bootstrap_steps"])
    reference_noise = bootstrap["initial_noise"].clone()
    initial = {}
    bootstrap_dir = Path(run_dir) / "bootstrap" / sample["dataset"] / f"{sample['index']:05}"
    bootstrap_path = bootstrap_dir / "bootstrap.json"
    bootstrap_meta = {**sample, "run_signature": resolved["signature"], "steps": resolved["bootstrap_steps"]}
    with tensor_image_to_pil(bootstrap["images"][0]) as image:
        source_masks = {}
        for method in resolved["methods"]:
            source = mask_source(method)
            if source not in source_masks:
                source_masks[source] = extract_mask(source, bootstrap, image, segmenter, accelerator.device)
            initial[method] = source_masks[source]
        if bootstrap_path.exists():
            if read_json(bootstrap_path) != bootstrap_meta:
                raise ValueError(f"Bootstrap metadata changed: {bootstrap_path}")
            with Image.open(bootstrap_dir / "image.png") as previous:
                if not np.array_equal(np.asarray(previous), np.asarray(image)):
                    raise RuntimeError("Bootstrap changed on resume; use the same deterministic runtime")
            for method, mask in initial.items():
                if not np.array_equal(read_binary(bootstrap_dir / f"{method}.png"), mask):
                    raise RuntimeError("Initial mask changed on resume; refusing to mix trajectories")
        else:
            save_png(bootstrap_dir / "image.png", image)
            for method, mask in initial.items():
                save_binary(bootstrap_dir / f"{method}.png", mask)
            write_json(bootstrap_path, bootstrap_meta)
    del bootstrap
    after_by_steps = {resolved["bootstrap_steps"]: bootstrap_rng}
    for steps, method, directory, info in pending:
        if info is None:
            history = [initial[method]]
            save_binary(directory / "masks" / "000.png", history[0])
            info = {**sample, "run_signature": resolved["signature"], "steps": steps, "method": method,
                    "passes": 0, "complete": False, "records": [], "image_passes": [],
                    "repeat_verified": False, "verification_unet_calls": 0}
            write_json(directory / "chain.json", info)
        else:
            history = [read_binary(directory / "masks" / f"{i:03}.png") for i in range(info["passes"] + 1)]
            if not np.array_equal(history[0], initial[method]):
                raise ValueError(f"The chain's M0 differs from the common bootstrap: {directory}")
            if method.endswith("_intersection"):
                for i in range(1, len(history)):
                    predicted = read_binary(directory / "predicted_masks" / f"{i:03}.png")
                    if not np.array_equal(history[i], update_mask(method, history[i - 1], predicted)):
                        raise ValueError(f"Saved masks violate cumulative intersection: {directory}, pass {i}")
        for iteration in range(info["passes"] + 1, resolved["max_passes"] + 1):
            result, after, seconds = run_pass(config, accelerator, pipeline, embeds, sample, steps, history[-1])
            if not torch.equal(reference_noise, result["initial_noise"]):
                raise RuntimeError("A pass did not use the common starting noise")
            if steps in after_by_steps and not torch.equal(after_by_steps[steps], after):
                raise RuntimeError("Random-number consumption changed within a step grid")
            after_by_steps[steps] = after
            with tensor_image_to_pil(result["images"][0]) as image:
                predicted, mask_seconds = timed_call(accelerator.device, extract_mask, method, result, image,
                                                    segmenter, accelerator.device)
                if resolved["verify_repeat"] and not info["repeat_verified"]:
                    repeat, repeat_rng, _ = run_pass(config, accelerator, pipeline, embeds, sample, steps, history[-1])
                    with tensor_image_to_pil(repeat["images"][0]) as repeat_image:
                        repeat_mask = extract_mask(method, repeat, repeat_image, segmenter, accelerator.device)
                    if (not torch.equal(result["images"], repeat["images"])
                            or not torch.equal(reference_noise, repeat["initial_noise"])
                            or not torch.equal(after, repeat_rng) or not np.array_equal(predicted, repeat_mask)):
                        raise RuntimeError("Identical mask/noise did not reproduce the output; convergence is not reliable")
                    info["repeat_verified"] = True
                    info["verification_unet_calls"] += steps
                    del repeat
                new_mask = update_mask(method, history[-1], predicted)
                added = int(np.count_nonzero(new_mask & ~history[-1]))
                removed = int(np.count_nonzero(history[-1] & ~new_mask))
                history.append(new_mask)
                row = inspect_history(history, resolved["stopping"])
                reason = row["stop_reason"] or ("max_passes" if iteration == resolved["max_passes"] else None)
                row.update(sampler_seconds=seconds, mask_seconds=mask_seconds, initial_noise_equal=True)
                if method.endswith("_intersection"):
                    initial_area = int(history[0].sum())
                    row.update(added_pixels=added, removed_pixels=removed,
                               predicted_foreground_fraction=float(predicted.mean()),
                               retained_initial_fraction=float(new_mask.sum() / initial_area) if initial_area else None,
                               discarded_prediction_fraction=float((predicted & ~new_mask).mean()))
                    save_binary(directory / "predicted_masks" / f"{iteration:03}.png", predicted)
                save_binary(directory / "masks" / f"{iteration:03}.png", new_mask)
                if iteration in resolved["save_image_passes"] or reason is not None:
                    save_png(directory / "images" / f"{iteration:03}.png", image)
                    info["image_passes"].append(iteration)
            info["records"].append(row)
            info.update(passes=iteration, complete=reason is not None, stop_reason=reason,
                        cycle_period=row["cycle_period"], chain_unet_calls=iteration * steps)
            write_json(directory / "chain.json", info)
            print(f"[Convergence] {sample['dataset']}/{sample['index']:05} | K={steps} | {method} | "
                  f"pass {iteration}/{resolved['max_passes']} | IoU={row['iou']:.6f} | "
                  f"changed={row['changed_pixels']}/4096 | {reason or 'running'}", flush=True)
            del result
            if reason is not None:
                break


def generate(resolved, run_dir, *, worker_index=0, worker_count=1):
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("Invalid worker shard")
    selected = [sample for i, sample in enumerate(samples(resolved)) if i % worker_count == worker_index]
    if all_complete(resolved, run_dir, selected):
        print("[Convergence] All chains are complete; generation skipped", flush=True)
        return
    from utils.setup import prepare_accelerator, prepare_pipeline

    config = ConfigDict(resolved["pipeline_config"])
    if torch.cuda.is_available():
        torch.cuda.set_device(config.dev_id)
    accelerator = prepare_accelerator(config, str(run_dir))
    if accelerator.num_processes != 1:
        raise ValueError("Use one process per convergence experiment")
    pipeline = segmenter = None
    try:
        pipeline = prepare_pipeline(config, accelerator, finetuning=False)
        pipeline.unet.eval()
        if pipeline.unet.config.sample_size != 64:
            raise ValueError("This experiment requires 64x64 latents")
        torch.backends.cudnn.benchmark = False
        if config.allow_tf32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
        if any(mask_source(method) == "rmbg" for method in resolved["methods"]):
            from make_dataset.background_masking import BackgroundMasking

            device = resolved["rmbg"]["device"]
            segmenter = BackgroundMasking(model_id=resolved["rmbg"]["model"],
                                          device=str(accelerator.device) if device == "auto" else device)
        negative = encode_prompts_list(pipeline, accelerator.device, [""])
        for sample in selected:
            generate_sample(resolved, run_dir, sample, config, accelerator, pipeline, segmenter, negative)
    finally:
        del pipeline, segmenter
        accelerator.free_memory()
        release_memory()
