"""Compare saved epoch inference, without generating images or loading models."""

import argparse
import csv
import json
from pathlib import Path
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


SAMPLER_COLORS = {"DM": "#707070", "AsynDM": "#2486a3", "dm_concave": "#bb852c"}
MATCHED_FIELDS = ("prompts", "samples_per_prompt", "seed", "order", "samplers")


def load_epochs(source):
    paths = {}
    for directory in source.iterdir():
        match = re.fullmatch(r"(?:ep|epoch_)(\d+)", directory.name)
        if not directory.is_dir() or match is None:
            continue
        epoch = int(match.group(1))
        if epoch in paths:
            raise ValueError(f"Multiple directories for epoch {epoch}")
        paths[epoch] = directory
    if not paths:
        raise ValueError(f"No epN or epoch_N directories found in {source}")
    epochs = []
    baseline = None
    for epoch, directory in sorted(paths.items()):
        path = directory / "generation.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("complete") is not True or manifest.get("order") != "round_major":
            raise ValueError(f"Expected complete round-major generation: {path}")
        prompts = manifest.get("prompts")
        if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p for p in prompts):
            raise ValueError(f"Expected nonempty prompt strings: {path}")
        samples = manifest.get("samples_per_prompt")
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
            raise ValueError(f"Expected a positive integer samples_per_prompt: {path}")
        if isinstance(manifest.get("seed"), bool) or not isinstance(manifest.get("seed"), int):
            raise ValueError(f"Missing or invalid seed: {path}")
        samplers = manifest.get("samplers")
        if (not isinstance(samplers, list) or not samplers or len(samplers) != len(set(samplers))
                or any(sampler not in SAMPLER_COLORS for sampler in samplers)):
            raise ValueError(f"Invalid sampler list: {path}")
        if baseline is None:
            baseline = manifest
        else:
            for field in MATCHED_FIELDS:
                if manifest[field] != baseline[field]:
                    raise ValueError(f"Epoch {epoch} differs in {field}; cannot align saved samples")
        for index in range(len(prompts) * samples):
            for sampler in samplers:
                image = directory / f"{index:05}_{sampler}.png"
                if not image.is_file():
                    raise FileNotFoundError(image)
        epochs.append({"epoch": epoch, "directory": directory, "manifest": manifest})
    return epochs


def plot_prompt(epochs, prompt_index, dataset, output):
    manifest = epochs[0]["manifest"]
    prompt = manifest["prompts"][prompt_index]
    num_prompts = len(manifest["prompts"])
    samples = manifest["samples_per_prompt"]
    samplers = manifest["samplers"]
    row_specs = [(sample, sampler) for sample in range(samples) for sampler in samplers]
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:80] or "prompt"
    filename = f"{dataset}_p{prompt_index:03}_{slug}.png"
    width = 3.5 * len(epochs) + 1
    title = textwrap.fill(prompt, width=max(40, int(width * 5)))
    extra_title_height = 0.35 * title.count("\n")
    header_height = 1.5 + extra_title_height
    height = 3.6 * len(row_specs) + header_height
    fig, axes = plt.subplots(len(row_specs), len(epochs), figsize=(width, height), squeeze=False)
    records = []
    try:
        for row, (sample_index, sampler) in enumerate(row_specs):
            image_index = sample_index * num_prompts + prompt_index
            for column, epoch in enumerate(epochs):
                ax = axes[row, column]
                path = epoch["directory"] / f"{image_index:05}_{sampler}.png"
                with Image.open(path) as image:
                    ax.imshow(image.convert("RGB"))
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(f"Epoch {epoch['epoch']}", fontsize=15, pad=12)
                if column == 0:
                    label = sampler if samples == 1 else f"{sampler}\nSeries {sample_index + 1}/{samples}"
                    ax.set_ylabel(label, rotation=0, labelpad=45, fontsize=14, ha="center", va="center")
                for spine in ax.spines.values():
                    spine.set_color(SAMPLER_COLORS[sampler])
                    spine.set_linewidth(3)
                records.append({"dataset": dataset, "prompt_index": prompt_index, "prompt": prompt,
                                "epoch": epoch["epoch"], "sampler": sampler, "pass": sample_index + 1,
                                "run_seed": manifest["seed"], "image_index": image_index,
                                "source_image": str(path), "comparison_image": filename})
        fig.suptitle(title, fontsize=20, y=1 - 0.12 / height)
        info = (f"{dataset} | prompt {prompt_index} | recorded run seed {manifest['seed']} | "
                f"{samples} sample(s) per prompt per sampler\n"
                "Matching prompt order and sample indices across saved epochs")
        fig.text(0.53, 1 - (0.75 + extra_title_height) / height, info, ha="center", va="center", fontsize=12)
        fig.subplots_adjust(left=0.05, right=0.993, bottom=0.03,
                            top=1 - header_height / height, wspace=0.05, hspace=0.08)
        fig.savefig(output / filename, dpi=160)
    finally:
        plt.close(fig)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Folder containing ep1, ep2, ... with generation.json and PNGs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", default="animal", help="Prompt set name used in labels and filenames")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.dataset):
        parser.error("--dataset must contain only letters, digits, underscores or hyphens")
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or source in output.parents:
        parser.error("Output must be outside the source results")
    epochs = load_epochs(source)
    manifest = epochs[0]["manifest"]
    print(f"Validated {len(epochs)} epochs, {len(manifest['prompts'])} prompts, "
          f"{manifest['samples_per_prompt']} samples, samplers {manifest['samplers']}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(len(manifest["prompts"])):
        records.extend(plot_prompt(epochs, index, args.dataset, output))
        print(f"Saved prompt {index + 1}/{len(manifest['prompts'])}", flush=True)
    with (output / "index.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(manifest['prompts'])} grids and {len(records)} image mappings in {output}")


if __name__ == "__main__":
    main()
