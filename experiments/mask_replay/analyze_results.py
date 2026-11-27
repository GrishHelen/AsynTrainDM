"""Compare completed mask replay runs using saved scores only; no models or images loaded."""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


METHODS = ("original", "rmbg", "last_attention")
METRICS = ("clip", "qwen")
COLORS = {"original": "#707879", "rmbg": "#21866c", "last_attention": "#377eaa"}
GROUPS = {
    "vs_base_mean_original": "vs Base + mean + original (COMMON baseline)",
    "vs_mean_original": "vs original + mean of the SAME model",
    "replay_vs_original": "replay vs original of the SAME model and mask mode",
    "optim_vs_mean": "optim vs mean of the SAME model and method",
}


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compatible_config(config):
    result = copy.deepcopy(config)
    result.pop("signature", None)
    result.pop("visualization", None)
    result["pipeline_config"]["sample"].pop("attn_mask_threshold_type", None)
    return result


def read_scores(path, manifest):
    prompts = manifest["prompts"]
    rounds = manifest["samples_per_prompt"]
    count = len(prompts) * rounds
    values = np.full((count, len(METRICS)), np.nan)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            i, metric = row["image_index"], row["metric"]
            require(type(i) is int and 0 <= i < count and metric in METRICS, f"Invalid index/metric: {path}")
            require(row["run_signature"] == manifest["run_signature"] and row["dataset"] == path.parent.name,
                    f"Wrong run or dataset: {path}")
            require(row["prompt_index"] == i % len(prompts) and row["sample_index"] == i // len(prompts),
                    f"Wrong round-major mapping: {path}")
            score = row["score"]
            require(type(score) in (int, float) and np.isfinite(score), f"Invalid score: {path}")
            column = METRICS.index(metric)
            require(np.isnan(values[i, column]) or values[i, column] == score, f"Conflicting duplicate: {path}")
            values[i, column] = score
    require(np.isfinite(values).all(), f"Incomplete per-image scores: {path}")
    return values.reshape(rounds, len(prompts), len(METRICS))


def model_label(model, config):
    if config["checkpoint"] is None:
        return "Base"
    training = config["pipeline_config"]["finetune"]
    if training["type"] == "asyndm" and training.get("use_masks"):
        return "BG"
    if training["type"] == "asyn" and training.get("ts_type") == "constant":
        return "Asyn/constant"
    return model


def load_runs(source):
    runs, inputs = {}, {}
    for path in sorted(source.glob("*/*/resolved_config.json")):
        directory = path.parent
        config = read_json(path)
        require(config.get("experiment") == "mask_replay", f"Not a mask replay run: {directory}")
        status = read_json(directory / "status.json")
        require(status.get("metrics_complete") is True and status.get("status") == "complete",
                f"Run is not complete: {directory}")
        mode = config["pipeline_config"]["sample"].get("attn_mask_threshold_type", "mean")
        require(mode in ("mean", "optim"), f"Unknown mask mode: {directory}")
        key = (directory.parent.name, mode)
        require(key not in runs, f"Multiple runs for {key}; select a source with one run per model/mode")
        prompt_sets = read_json(directory / "prompt_sets.json")
        require(list(prompt_sets) == config["datasets"], f"Dataset names/order mismatch: {directory}")
        summary = read_csv(directory / "summary.csv")
        expected = {(m, d) for m in METHODS for d in prompt_sets}
        require(len(summary) == len(expected) and {(r["experiment"], r["dataset"]) for r in summary} == expected,
                f"Incomplete/duplicate summary rows: {directory}")
        indexed = {(r["experiment"], r["dataset"]): r for r in summary}
        values = {}
        for method, dataset in ((m, d) for m in METHODS for d in prompt_sets):
            folder = directory / method / dataset
            manifest = read_json(folder / "generation.json")
            require(manifest.get("complete") is True and manifest.get("order") == "round_major"
                    and manifest.get("samplers") == ["AsynDM"] and manifest.get("experiment") == method,
                    f"Invalid generation manifest: {folder}")
            require(manifest["prompts"] == prompt_sets[dataset]["prompts"]
                    and manifest["seed"] == config["seed"]
                    and manifest["samples_per_prompt"] == config["samples_per_prompt"],
                    f"Inconsistent generation settings: {folder}")
            require(manifest.get("attention_mask_type", mode) == mode, f"Wrong mask mode: {folder}")
            samples = read_scores(folder / "scores.jsonl", manifest)
            measured = read_json(folder / "metrics.json")
            row = indexed[method, dataset]
            require(measured.get("complete") is True and row["complete"].lower() == "true",
                    f"Incomplete metric summary: {folder}")
            for field, expected_count in (("seed", config["seed"]), ("num_prompts", samples.shape[1]),
                                          ("samples_per_prompt", samples.shape[0]),
                                          ("num_images", samples.shape[0] * samples.shape[1])):
                require(int(row[field]) == expected_count and measured[field] == expected_count,
                        f"Incorrect {field}: {folder}")
            require(row.get("attention_mask_type", mode) == mode, f"Summary mask mismatch: {folder}")
            for column, metric in enumerate(METRICS):
                per_prompt = samples[:, :, column].mean(axis=0)
                require(np.allclose(per_prompt, measured[f"{metric}_per_prompt"], rtol=0, atol=1e-10)
                        and np.isclose(per_prompt.mean(), float(row[metric]), rtol=0, atol=1e-10)
                        and np.isclose(per_prompt.mean(), measured[metric], rtol=0, atol=1e-10),
                        f"Raw scores disagree with summaries: {folder} / {metric}")
            values[method, dataset] = samples
        runs[key] = {"config": config, "prompt_sets": prompt_sets, "samples": values,
                     "directory": directory, "label": model_label(key[0], config)}
        for input_path in [path, directory / "status.json", directory / "prompt_sets.json",
                           directory / "summary.csv", *directory.glob("*/*/scores.jsonl"),
                           *directory.glob("*/*/metrics.json"), *directory.glob("*/*/generation.json")]:
            inputs[str(input_path.resolve())] = hashlib.sha256(input_path.read_bytes()).hexdigest()
    require(bool(runs), f"No saved runs found in {source}")
    reference = next(iter(runs.values()))
    for (model, mode), run in runs.items():
        require(run["prompt_sets"] == reference["prompt_sets"], "Prompt/object annotations differ across runs")
        for field in ("seed", "samples_per_prompt"):
            require(run["config"][field] == reference["config"][field], f"Runs differ in {field}")
        if mode == "optim":
            require((model, "mean") in runs, f"Missing mean baseline for {model}")
            require(compatible_config(run["config"]) == compatible_config(runs[model, "mean"]["config"]),
                    f"Non-mask settings differ between mean/optim for {model}")
    return runs, inputs


def percent_change(value, baseline):
    require(np.all(np.asarray(baseline) > 0), "Non-positive baseline: percentage change is undefined")
    return 100 * (value / baseline - 1)


def intervals(draws):
    return np.quantile(draws, (0.025, 0.975), axis=0)


def average_absolute_scores(rows):
    groups = {}
    for row in rows:
        groups.setdefault(identifier(row), []).append(row)
    return [{**{field: group[0][field] for field in ("model", "label", "mask", "method")},
             "num_datasets": len(group),
             **{metric: float(np.mean([row[metric] for row in group])) for metric in METRICS}}
            for group in groups.values()]


def make_tables(runs, bootstrap_draws, seed):
    base_models = [model for (model, mode), run in runs.items()
                   if mode == "mean" and run["config"]["checkpoint"] is None]
    require(len(base_models) <= 1, "Multiple checkpoint-free mean runs: common Base baseline is ambiguous")
    datasets = list(next(iter(runs.values()))["prompt_sets"])
    rng = np.random.default_rng(seed)
    # Resample prompts, keeping all rounds together and pairing every method and metric.
    indices = {d: rng.integers(0, len(next(iter(runs.values()))["prompt_sets"][d]["prompts"]),
                               size=(bootstrap_draws, len(next(iter(runs.values()))["prompt_sets"][d]["prompts"])))
               for d in datasets}
    absolute, per_prompt, per_round, run_rows = [], [], [], []
    means, boot = {}, {}
    for (model, mode), run in runs.items():
        config = run["config"]
        run_rows.append({"model": model, "label": run["label"], "mask": mode, "seed": config["seed"],
                         "precision": config["pipeline_config"]["mixed_precision"],
                         "checkpoint": config["checkpoint"], "directory": str(run["directory"].resolve())})
        for (method, dataset), samples in run["samples"].items():
            prompts = run["prompt_sets"][dataset]["prompts"]
            pp = samples.mean(axis=0)
            common = {"model": model, "label": run["label"], "mask": mode, "method": method, "dataset": dataset}
            absolute.append({**common, "seed": config["seed"], "num_prompts": len(prompts),
                             "samples_per_prompt": samples.shape[0], "num_images": samples.shape[0] * len(prompts),
                             "clip": float(pp[:, 0].mean()), "qwen": float(pp[:, 1].mean())})
            for i, prompt in enumerate(prompts):
                per_prompt.append({**common, "prompt_index": i, "prompt": prompt,
                                   "clip": float(pp[i, 0]), "qwen": float(pp[i, 1])})
            for i, values in enumerate(samples.mean(axis=1)):
                per_round.append({**common, "round": i + 1, "clip": float(values[0]), "qwen": float(values[1])})
            means[model, mode, method, dataset] = pp.mean(axis=0)
            boot[model, mode, method, dataset] = pp[indices[dataset]].mean(axis=1)
    comparisons, aggregates = [], []
    for model, mode in runs:
        for method in METHODS:
            references = [("vs_mean_original", model, "mean", "original")]
            if base_models:
                references.append(("vs_base_mean_original", base_models[0], "mean", "original"))
            if method != "original":
                references.append(("replay_vs_original", model, mode, "original"))
            if mode == "optim":
                references.append(("optim_vs_mean", model, "mean", method))
            for group, baseline_model, baseline_mode, baseline_method in references:
                common = {"group": group, "model": model, "label": runs[model, mode]["label"],
                          "mask": mode, "method": method, "baseline_mask": baseline_mode,
                          "baseline_method": baseline_method, "baseline_model": baseline_model}
                changes, sampled = [], []
                for dataset in datasets:
                    value = means[model, mode, method, dataset]
                    base = means[baseline_model, baseline_mode, baseline_method, dataset]
                    change = percent_change(value, base)
                    draws = percent_change(boot[model, mode, method, dataset],
                                           boot[baseline_model, baseline_mode, baseline_method, dataset])
                    low, high = intervals(draws)
                    changes.append(change)
                    sampled.append(draws)
                    for i, metric in enumerate(METRICS):
                        comparisons.append({**common, "dataset": dataset, "metric": metric,
                                            "baseline_mean": float(base[i]), "mean": float(value[i]),
                                            "delta": float(value[i] - base[i]), "change_pct": float(change[i]),
                                            "ci_low_pct": float(low[i]), "ci_high_pct": float(high[i])})
                changes = np.asarray(changes)
                sampled = np.stack(sampled, axis=1)
                summaries = [("across_datasets", "all", metric, changes[:, i].mean(), sampled[:, :, i].mean(axis=1))
                             for i, metric in enumerate(METRICS)]
                summaries += [("across_metrics", d, "QWEN+CLIP", changes[i].mean(), sampled[:, i].mean(axis=1))
                              for i, d in enumerate(datasets)]
                summaries += [("overall", "all", "QWEN+CLIP", changes.mean(), sampled.mean(axis=(1, 2)))]
                for scope, dataset, metric, value, draws in summaries:
                    low, high = intervals(draws)
                    aggregates.append({**common, "scope": scope, "dataset": dataset, "metric": metric,
                                       "change_pct": float(value), "ci_low_pct": float(low), "ci_high_pct": float(high)})
    return {"absolute_scores": absolute, "absolute_mean_across_datasets": average_absolute_scores(absolute),
            "per_prompt": per_prompt, "per_round": per_round,
            "comparison": comparisons, "aggregated_scores": aggregates, "runs": run_rows}


def write_csv(path, rows):
    require(bool(rows), f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_workbook(path, tables):
    workbook = Workbook()
    workbook.remove(workbook.active)
    sheets = {"absolute_scores": tables["absolute_scores"],
              "absolute_mean_across_datasets": tables["absolute_mean_across_datasets"], "runs": tables["runs"]}
    sheets.update({group: [r for r in tables["comparison"] if r["group"] == group] for group in GROUPS})
    sheets.update({"aggregated_scores": tables["aggregated_scores"], "per_prompt": tables["per_prompt"],
                   "per_round": tables["per_round"]})
    for name, rows in sheets.items():
        if not rows:
            continue
        sheet = workbook.create_sheet(name)
        sheet.append(list(rows[0]))
        for row in rows:
            sheet.append(list(row.values()))
        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="286556")
        for column in sheet.columns:
            sheet.column_dimensions[get_column_letter(column[0].column)].width = min(65, max(14, max(len(str(c.value or "")) for c in column[:80]) + 2))
            for cell in column[1:]:
                if isinstance(cell.value, float):
                    cell.number_format = "0.000000"
    notes = workbook.create_sheet("notes")
    notes.append(["Notes"])
    for note in analysis_notes():
        notes.append([note])
    notes.column_dimensions["A"].width = 140
    workbook.save(path)


def analysis_notes():
    return [
        "Each score averages samples within a prompt, then prompts. CLIP and Qwen are separate metrics.",
        "absolute_mean_across_datasets averages absolute dataset means with equal dataset weights, separately for CLIP and Qwen.",
        "change_pct = 100 * (method mean / baseline mean - 1). Percentages are stored as percentage points, not fractions.",
        "vs_base_mean_original compares every setup with the same checkpoint-free mean/original run; omitted when that baseline is absent.",
        "Aggregates average percentage changes with equal dataset/metric weights; QWEN+CLIP is a descriptive convention, not a calibrated quality metric.",
        "95% paired percentile bootstrap intervals resample prompts with all their rounds; no multiple-comparison correction.",
        "One training checkpoint and one continuous sampling seed per run: intervals do not measure across-training-seed uncertainty.",
        "Bold plot entries improve both point-estimate metrics on all datasets; bold does not mean statistical significance.",
        "Base uses fp16; these fine-tuned runs use no mixed precision. Cross-model absolute rankings are descriptive, not controlled fine-tuning effects.",
        "Each model/mask mode generates its own first image and replay mask. Optim changes the whole pipeline, not just the final fixed mask.",
        "Original costs one denoising pass; replay requires the first pass plus a second pass (and segmentation for RMBG).",
        "Historical code, hardware, library versions and model weights were not fingerprinted by the experiment runner.",
        "Sources are read-only. The analysis does not regenerate images, rescore them, or merge incompatible legacy workbook observations.",
    ]


def identifier(row):
    return row["model"], row["mask"], row["method"]


def plot_panels(rows, panels, path, title, footer, percent=True, bold_keys=()):
    columns = 2 if len(panels) > 1 else 1
    nrows = (len(panels) + columns - 1) // columns
    count = max(len([r for r in rows if all(r[k] == v for k, v in filters.items())]) for _, filters in panels)
    fig, axes = plt.subplots(nrows, columns, figsize=(12 * columns, max(3.8, count * 0.30 + 1.2) * nrows + 1.2), squeeze=False)
    for ax, (panel_title, filters) in zip(axes.flat, panels):
        selected = [r for r in rows if all(r[k] == v for k, v in filters.items())]
        field = "change_pct" if percent else "mean"
        selected.sort(key=lambda r: r[field], reverse=True)
        require(bool(selected), f"Empty plot panel: {panel_title}")
        values = np.asarray([r[field] for r in selected])
        lower = np.array([r.get("ci_low_pct", r[field]) for r in selected])
        upper = np.array([r.get("ci_high_pct", r[field]) for r in selected])
        lo, hi = min(lower.min(), values.min()), max(upper.max(), values.max())
        if percent:
            lo, hi = min(0, lo), max(0, hi)
        span = max(hi - lo, 0.01 if not percent else 1)
        for i, r in enumerate(selected):
            ax.barh(i, r[field], height=.64, color=COLORS[r["method"]],
                    hatch="///" if r["mask"] == "optim" else None, edgecolor="white", linewidth=.4)
            if percent:
                ax.hlines(i, lower[i], upper[i], color="#62696b", lw=.9)
                ax.plot([lower[i], upper[i]], [i, i], "|", color="#62696b", ms=4)
            value = f"{r[field]:+.2f}%" if percent else f"{r[field]:.4f}"
            ax.text(1.01, i, value, transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                    fontweight="bold" if identifier(r) in bold_keys else "normal")
        ax.set_yticks(range(len(selected)), [f"{r['label']} | {r['mask']} | {r['method']}" for r in selected], fontsize=9)
        for label, row in zip(ax.get_yticklabels(), selected):
            label.set_fontweight("bold" if identifier(row) in bold_keys else "normal")
        ax.invert_yaxis()
        ax.set_xlim(lo - span * .08, hi + span * .08)
        ax.set_title(panel_title, fontsize=12, pad=12)
        ax.set_xlabel("Change relative to specified baseline (%)" if percent else "Absolute score (axis truncated)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.16)
        ax.set_axisbelow(True)
        if percent:
            ax.axvline(0, color="#777777", lw=.8)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    height = fig.get_figheight()
    fig.suptitle(title, fontsize=16, y=1 - .05 / height)
    legend = [Patch(facecolor=COLORS[m], label=m) for m in METHODS]
    legend += [Patch(facecolor="white", edgecolor="#888888", hatch="///", label="optim (mean: solid)")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, 1 - .32 / height), ncol=4, frameon=False)
    fig.text(.5, .06 / height, footer, ha="center", va="bottom", fontsize=9)
    footer_height = .20 + .18 * len(footer.splitlines())
    fig.tight_layout(rect=(0, footer_height / height, .99, 1 - .85 / height))
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_plots(output, tables):
    datasets = list(dict.fromkeys(r["dataset"] for r in tables["absolute_scores"]))
    panels = [(f"{d} | {m.upper()}", {"dataset": d, "metric": m}) for d in datasets for m in METRICS]
    absolute = [{**r, "metric": m, "mean": r[m]} for r in tables["absolute_scores"] for m in METRICS]
    plot_panels(absolute, panels, output / "absolute_scores.png", "Mask replay | all recorded absolute scores",
                "Cross-model comparisons are descriptive: Base fp16; Asyn/constant and BG full precision.\n"
                "Original: one pass; replay: two passes. Same source model within each label.", percent=False)
    averaged = [{**r, "metric": m, "mean": r[m]} for r in tables["absolute_mean_across_datasets"] for m in METRICS]
    plot_panels(averaged, [(m.upper(), {"metric": m}) for m in METRICS],
                output / "absolute_scores_mean_across_datasets.png", "Mask replay | absolute scores averaged across datasets",
                "Equal dataset weights: " + ", ".join(datasets) + ". CLIP and Qwen averaged separately.\n"
                "Cross-model comparisons are descriptive: Base fp16; Asyn/constant and BG full precision.\n"
                "Original: one pass; replay: two passes. Same source model within each label.", percent=False)
    for group, description in GROUPS.items():
        directory = output / group
        directory.mkdir(exist_ok=True)
        rows = [r for r in tables["comparison"] if r["group"] == group]
        aggregate = [r for r in tables["aggregated_scores"] if r["group"] == group]
        if not rows:
            continue
        keys = set(identifier(r) for r in rows)
        bold = {key for key in keys if all(r["change_pct"] > 0 for r in rows if identifier(r) == key)}
        footer = ("Paired 95% prompt-bootstrap intervals; no multiple-comparison correction. Bold: all dataset/metric means improve, not significance.\n"
                  "Colors: replay method; hatch: optim. Each model/mode uses its own first-pass image and derived masks.")
        if group == "vs_base_mean_original":
            footer += ("\nCommon baseline: Base + mean + original. Base fp16; fine-tuned runs full precision. "
                       "Original: one pass; replay: two. Cross-model effects are descriptive.")
        write_csv(directory / "comparison.csv", rows)
        write_csv(directory / "aggregated_scores.csv", aggregate)
        plot_panels(rows, panels, directory / "relative_scores.png", f"Mask replay | {description}", footer, bold_keys=bold)
        for scope, filename, selections in (
            ("across_datasets", "mean_across_datasets.png", [(m.upper(), {"metric": m}) for m in METRICS]),
            ("across_metrics", "mean_across_metrics.png", [(d, {"dataset": d}) for d in datasets]),
            ("overall", "mean_overall.png", [("QWEN+CLIP | equal dataset weights", {})]),
        ):
            selected = [r for r in aggregate if r["scope"] == scope]
            plot_panels(selected, selections, directory / filename, f"Mask replay | {description}",
                        footer + "\nAggregates average percentage changes; QWEN+CLIP is descriptive, not a calibrated quality score.", bold_keys=bold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261010)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    require(output != source and source not in output.parents and output not in source.parents,
            "Output must be separate from the source run tree")
    require(args.bootstrap_draws >= 100, "Use at least 100 bootstrap draws")
    runs, hashes = load_runs(source)
    print(f"Validated {len(runs)} runs and their per-image scores", flush=True)
    tables = make_tables(runs, args.bootstrap_draws, args.bootstrap_seed)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    write_workbook(output / "mask_replay.xlsx", tables)
    make_plots(output, tables)
    settings = {"source": str(source), "runs": tables["runs"], "bootstrap_draws": args.bootstrap_draws,
                "bootstrap_seed": args.bootstrap_seed, "bootstrap_unit": "prompt, all rounds retained",
                "comparisons": GROUPS, "notes": analysis_notes(), "source_sha256": hashes}
    (output / "analysis_settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    for path, digest in hashes.items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, f"Source changed during analysis: {path}")
    print(f"Saved {len(tables['absolute_scores'])} absolute rows, {len(tables['comparison'])} comparisons and plots to {output}")


if __name__ == "__main__":
    main()
