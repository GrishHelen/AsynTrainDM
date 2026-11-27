import csv
import html
import math
import textwrap
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from experiments.mask_ablation.run import make_evaluator
from experiments.mask_ablation.storage import read_json, write_json
from experiments.mask_replay.generation import release_memory
from experiments.mask_replay.visualization import font

from .config import chain_directory, samples
from .convergence import distance
from .generation import all_complete, load_chain, read_binary, save_png


def chains(resolved, run_dir):
    for sample in samples(resolved):
        for steps in resolved["steps_per_pass"]:
            for method in resolved["methods"]:
                directory = chain_directory(run_dir, sample, steps, method)
                info = load_chain(directory, resolved, sample, steps, method)
                if info is not None:
                    yield directory, info


def load_scores(directory, info):
    path = directory / "scores.json"
    if not path.exists():
        return {"run_signature": info["run_signature"], "scores": {"clip": {}, "qwen": {}}}
    saved = read_json(path)
    if saved.get("run_signature") != info["run_signature"] or set(saved.get("scores", {})) != {"clip", "qwen"}:
        raise ValueError(f"Wrong score metadata: {path}")
    for values in saved["scores"].values():
        for step, value in values.items():
            if str(int(step)) != step or int(step) not in info["image_passes"] or not math.isfinite(value):
                raise ValueError(f"Invalid score in {path}")
    return saved


def score(resolved, run_dir):
    if not all_complete(resolved, run_dir):
        raise ValueError("Finish generation before scoring")
    for metric in ("clip", "qwen"):
        evaluator = None
        try:
            for directory, info in chains(resolved, run_dir):
                saved = load_scores(directory, info)
                for step in info["image_passes"]:
                    if str(step) in saved["scores"][metric]:
                        continue
                    if evaluator is None:
                        evaluator = make_evaluator(metric, resolved)
                    with Image.open(directory / "images" / f"{step:03}.png") as image:
                        value = float(evaluator.evaluate_scores([image.convert("RGB")], [info["prompt"]])[0])
                    if not math.isfinite(value):
                        raise ValueError("Nonfinite quality score")
                    saved["scores"][metric][str(step)] = value
                    write_json(directory / "scores.json", saved)
                print(f"[Convergence] scored {metric}: {directory.relative_to(run_dir)}", flush=True)
        finally:
            del evaluator
            release_memory()


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_timeline(path, directory, info, masks, bootstrap):
    size, columns = 96, min(8, max(4, len(masks), len(info["image_passes"]) + 1))
    width = columns * size * 2
    lines = textwrap.wrap(info["prompt"], max(30, width // 9))
    top = 30 + 22 * len(lines)
    mask_rows = math.ceil(len(masks) / columns)
    image_steps = [0, *info["image_passes"]]
    image_rows = math.ceil(len(image_steps) / columns)
    canvas = Image.new("RGB", (width, top + mask_rows * 126 + image_rows * 216 + 30), "white")
    draw = ImageDraw.Draw(canvas)
    draw.multiline_text((8, 5), "\n".join(lines), fill="black", font=font(15), spacing=4)
    for i, mask in enumerate(masks):
        x, y = (i % columns) * size * 2, top + (i // columns) * 126
        binary = Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(binary, (x, y))
        changes = np.full((64, 64, 3), 235, dtype=np.uint8)
        if i:
            changes[mask & ~masks[i - 1]] = [20, 170, 100]
            changes[~mask & masks[i - 1]] = [220, 50, 70]
        change_image = Image.fromarray(changes).resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(change_image, (x + size, y))
        draw.text((x + 4, y + size + 3), f"M{i} | white=foreground", fill="black", font=font(11))
    offset = top + mask_rows * 126
    for i, step in enumerate(image_steps):
        source = bootstrap if step == 0 else directory / "images" / f"{step:03}.png"
        if not source.exists():
            continue
        with Image.open(source) as image:
            canvas.paste(image.convert("RGB").resize((size * 2, size * 2)),
                         ((i % columns) * size * 2, offset + (i // columns) * 216))
        draw.text(((i % columns) * size * 2 + 4, offset + (i // columns) * 216 + size * 2 + 3),
                  "bootstrap" if step == 0 else f"image after pass {step}", fill="black", font=font(12))
    draw.text((8, canvas.height - 24), "Changes: green=added, red=removed. M0 is unchanged initialization.",
              fill="black", font=font(13))
    save_png(path, canvas)
    canvas.close()


def diagnostic_plots(run_dir, directory, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    masks = [read_binary(directory / "masks" / f"{i:03}.png") for i in range(info["passes"] + 1)]
    output = run_dir / "diagnostics" / f"steps_{info['steps']}" / info["method"] / info["dataset"]
    output.mkdir(parents=True, exist_ok=True)
    index = f"{info['index']:05}"
    bootstrap = run_dir / "bootstrap" / info["dataset"] / index / "image.png"
    save_timeline(output / f"{index}.png", directory, info, masks, bootstrap)
    matrix = np.array([[1 - distance(a, b)["iou"] for b in masks] for a in masks])
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    steps = [r["pass"] for r in info["records"]]
    axes[0].plot(steps, [r["iou"] for r in info["records"]], marker=".")
    axes[0].set(title="IoU with previous mask", xlabel="Pass", ylim=(-.02, 1.02))
    axes[1].plot(steps, [r["changed_fraction"] for r in info["records"]], marker=".")
    axes[1].set(title="Fraction of changed pixels", xlabel="Pass", ylim=(-.01, 1.01))
    plot = axes[2].imshow(matrix, vmin=0, vmax=1, cmap="viridis", origin="lower")
    axes[2].set(title="Pairwise mask distance: 1 - IoU", xlabel="Mask index", ylabel="Mask index")
    fig.colorbar(plot, ax=axes[2])
    axes[3].plot(range(len(masks)), [m.mean() * 100 for m in masks], label="Used mask")
    if info["method"].endswith("_intersection"):
        axes[3].plot(steps, [r["predicted_foreground_fraction"] * 100 for r in info["records"]],
                     label="New prediction", linestyle="--")
    axes[3].set(title="Foreground area", xlabel="Pass", ylabel="Image area (%)", ylim=(0, 100))
    axes[3].legend()
    fig.suptitle("\n".join(textwrap.wrap(info["prompt"], 110)), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .86))
    fig.savefig(output / f"{index}_distances.png", dpi=130)
    plt.close(fig)
    return output / f"{index}.png", output / f"{index}_distances.png"


def write_report(resolved, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    records, summaries, quality, viewers = [], [], [], []
    for directory, info in chains(resolved, run_dir):
        common = {key: info[key] for key in ("dataset", "index", "prompt_index", "sample_index", "seed", "prompt", "steps", "method")}
        records.extend({**common, **row} for row in info["records"])
        last = info["records"][-1] if info["records"] else {}
        initial_area = float(read_binary(directory / "masks" / "000.png").mean())
        empty_passes = ([0] if initial_area == 0 else []) + [r["pass"] for r in info["records"] if r["empty"]]
        summaries.append({**common, "passes": info["passes"], "complete": info["complete"],
                          "stop_reason": info.get("stop_reason"), "cycle_period": info.get("cycle_period"),
                          "last_iou": last.get("iou"), "foreground_fraction": last.get("foreground_fraction"),
                          "degenerate": last.get("empty", False) or last.get("full", False),
                          "ever_degenerate": initial_area in (0, 1) or any(r["empty"] or r["full"] for r in info["records"]),
                          "first_empty_pass": min(empty_passes) if empty_passes else None,
                          "initial_foreground_fraction": initial_area,
                          "retained_initial_fraction": last.get("retained_initial_fraction"),
                          "predicted_foreground_fraction": last.get("predicted_foreground_fraction"),
                          "repeat_verified": info["repeat_verified"],
                          "chain_unet_calls": info.get("chain_unet_calls", 0),
                          "verification_unet_calls": info["verification_unet_calls"]})
        saved = load_scores(directory, info)["scores"]
        for step in info["image_passes"]:
            clip, qwen = saved["clip"].get(str(step)), saved["qwen"].get(str(step))
            quality.append({**common, "pass": step, "final": info["complete"] and step == info["passes"],
                            "clip": clip, "qwen": qwen,
                            "combined": (clip + qwen / 9) / 2 if clip is not None and qwen is not None else None})
        if info["passes"]:
            timeline, distances = diagnostic_plots(run_dir, directory, info)
            viewers.append((info, timeline.relative_to(run_dir).as_posix(), distances.relative_to(run_dir).as_posix()))
    common_fields = ["dataset", "index", "prompt_index", "sample_index", "seed", "prompt", "steps", "method"]
    write_csv(run_dir / "transitions.csv", records, common_fields + ["pass", "iou", "changed_pixels", "changed_fraction",
              "foreground_fraction", "empty", "full", "iou_to_initial", "window_min_iou", "window_max_changed_fraction",
              "cycle_period", "recurrence_period", "stop_reason", "sampler_seconds", "mask_seconds", "initial_noise_equal",
              "added_pixels", "removed_pixels", "predicted_foreground_fraction", "retained_initial_fraction",
              "discarded_prediction_fraction"])
    write_csv(run_dir / "chains.csv", summaries, common_fields + ["passes", "complete", "stop_reason", "cycle_period",
              "last_iou", "foreground_fraction", "degenerate", "ever_degenerate", "first_empty_pass",
              "initial_foreground_fraction", "retained_initial_fraction", "predicted_foreground_fraction",
              "repeat_verified", "chain_unet_calls", "verification_unet_calls"])
    write_csv(run_dir / "quality.csv", quality, common_fields + ["pass", "final", "clip", "qwen", "combined"])
    aggregate = []
    for dataset, data in resolved["datasets"].items():
        for steps in resolved["steps_per_pass"]:
            for method in resolved["methods"]:
                group = [r for r in summaries if (r["dataset"], r["steps"], r["method"]) == (dataset, steps, method)]
                stable = [r for r in group if r["stop_reason"] in ("stable_exact", "stable_approx")]
                aggregate.append({"dataset": dataset, "steps": steps, "method": method,
                                  "expected_chains": len(data["prompts"]) * resolved["samples_per_prompt"],
                                  "completed_chains": sum(r["complete"] for r in group),
                                  "stable_exact": sum(r["stop_reason"] == "stable_exact" for r in group),
                                  "stable_approx": sum(r["stop_reason"] == "stable_approx" for r in group),
                                  "cycles_at_end": sum(r["cycle_period"] is not None for r in group),
                                  "degenerate": sum(r["degenerate"] for r in group),
                                  "ever_degenerate": sum(r["ever_degenerate"] for r in group),
                                  "stable_nondegenerate": sum(not r["degenerate"] for r in stable),
                                  "mean_stop_pass_stable_only": float(np.mean([r["passes"] for r in stable])) if stable else None})
    write_json(run_dir / "summary.json", aggregate)
    write_csv(run_dir / "summary.csv", aggregate, list(aggregate[0]))
    metric_groups = defaultdict(list)
    for row in quality:
        if row["clip"] is None or row["qwen"] is None:
            continue
        key = (row["dataset"], row["steps"], row["method"])
        metric_groups[(*key, f"pass_{row['pass']}")].append(row)
        if row["final"]:
            metric_groups[(*key, "final_variable_budget")].append(row)
    metric_rows = []
    for (dataset, steps, method, stage), group in sorted(metric_groups.items()):
        by_prompt = defaultdict(list)
        for row in group:
            by_prompt[row["prompt_index"]].append(row)
        metric_rows.append({"dataset": dataset, "steps": steps, "method": method, "stage": stage,
                            "observed_prompts": len(by_prompt), "num_images": len(group),
                            **{metric: float(np.mean([np.mean([r[metric] for r in items]) for items in by_prompt.values()]))
                               for metric in ("clip", "qwen", "combined")}})
    write_csv(run_dir / "quality_summary.csv", metric_rows,
              ["dataset", "steps", "method", "stage", "observed_prompts", "num_images", "clip", "qwen", "combined"])
    write_json(run_dir / "metrics.json", metric_rows)
    page = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Mask convergence</title>',
            '<style>body{font:15px sans-serif;margin:24px;color:#222}table{border-collapse:collapse}'
            'th,td{padding:7px;border:1px solid #ccc}img{max-width:100%;height:auto}'
            'p{max-width:1100px;overflow-wrap:anywhere}</style><h1>Mask convergence: experiment A</h1>',
            '<p>M0 comes from a common dynamic bootstrap. No perturbations. All passes restart from the same noise. '
            'Exact stability and approximate stability are separate outcomes; cycles are NOT convergence. '
            'Approximate stopping is an empirical criterion, not a proof of future convergence. '
            'Empty/full masks are reported even when stable.</p>',
            '<p>Intersection variants use M(i) = M(i-1) AND prediction(i), including M0. '
            'They can only shrink: stability can mean loss of objects, not better localization. '
            'Area plots compare the retained mask with the new prediction; predicted_masks stores the latter. '
            'Image i was generated using M(i-1), and yields M(i) for the next pass.</p>',
            '<p>Pass counts exclude bootstrap and the repeat-verification call. '
            'Quality scores are optional: run --stage score after generation. Late-pass quality means use only '
            'chains that reached that pass (survivor bias); stopped masks/images are NOT carried forward. '
            'Final-image means have variable budgets. Means average samples within prompt, then prompts.</p>',
            '<p><a href="summary.csv">Summary</a> | <a href="chains.csv">Chains</a> | '
            '<a href="transitions.csv">Every transition</a> | <a href="quality.csv">Image scores</a> | '
            '<a href="quality_summary.csv">Quality means</a></p>']
    page.append('<table><tr>' + ''.join(f'<th>{key}</th>' for key in aggregate[0]) + '</tr>')
    for row in aggregate:
        page.append('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in row.values()) + '</tr>')
    page.append('</table>')
    for info, timeline, distances in viewers:
        page.extend([f'<h2>{html.escape(info["dataset"])} / {info["index"]:05} | K={info["steps"]} | {info["method"]}</h2>',
                     f'<p>{html.escape(info["prompt"])}<br>Seed {info["seed"]}, passes {info["passes"]}: '
                     f'{info.get("stop_reason") or "running"}</p>',
                     f'<p><a href="{timeline}">Mask/image timeline</a> | <a href="{distances}">Convergence and pairwise distances</a></p>',
                     f'<a href="{timeline}"><img loading="lazy" src="{timeline}" alt="Mask timeline"></a>',
                     f'<a href="{distances}"><img loading="lazy" src="{distances}" alt="Mask distances"></a>'])
    page.append('</html>')
    (run_dir / "index.html").write_text('\n'.join(page), encoding="utf-8")
    for row in aggregate:
        print(f"[Convergence] {row['dataset']} K={row['steps']} {row['method']} | "
              f"exact={row['stable_exact']} approx={row['stable_approx']} cycles={row['cycles_at_end']} "
              f"| complete={row['completed_chains']}/{row['expected_chains']}", flush=True)
    for row in metric_rows:
        print(f"[Convergence] {row['dataset']} K={row['steps']} {row['method']} {row['stage']} | "
              f"CLIP={row['clip']:.6f} Qwen={row['qwen']:.6f} images={row['num_images']}", flush=True)
    return aggregate
