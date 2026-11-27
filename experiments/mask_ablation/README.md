# Dynamic Mask Ablations

Inference-only experiments with independently selectable parts of robust
cross-attention masks. No training, relative scores, or statistical comparisons
are run. Only AsynDM images are generated. Existing training and ordinary sampling
keep their original behavior unless `sample.mask_ablation` is explicitly set.

## Configuration

Start with `configs/original.json`, `configs/full_robust.json`, or
`configs/closing.json`. Set `model_config` to a saved experiment `config.json`.
The pretrained SD reference, LoRA architecture, scheduler settings, CFG, item_k,
and precision are inherited from it. `checkpoint` is mandatory:

- `null`: explicitly use the base pretrained model without LoRA checkpoint weights.
- A `.pth` path: use that checkpoint with the LoRA settings from `model_config`.

The filename or experiment name is never used to guess which checkpoint to load.
An optional `pretrained_model` overrides the SD model directory/Hub ID, e.g. when
the model config was written on another machine.

All relative paths in the experiment JSON are relative to that JSON, not the
shell working directory. An inherited relative SD model path is relative to its
source model config. Use absolute paths on the cluster. `datasets` are names from
`config/prompt`; only their names are stored in the resolved config. Generation
loads prompts and object markup from those files. Scoring and reporting a saved
run use the prompts recorded alongside the generated images in `generation.json`.

Generation uses the same function as **`metrics/gen_images.py`**, including its
precision context. This metric path generates one image at a time, even if the
saved model config has `sample.batch_size=4`. That setting controls visual
sampling elsewhere; neither that code nor the source config is changed here.
No extra batch images are generated or discarded.

`samples_per_prompt` defaults to 1 and means the number of complete passes over
the prompt set. For prompts A, B, C and `samples_per_prompt=2`, the order is
A, B, C, A, B, C. Each visit produces one saved/scored image. RNG is seeded once
per dataset, then the SAME AsynDM generator continues across all prompts and
passes, including noise consumed by denoising steps. It is not reset per prompt
or per pass. Running separate CLI processes would reset the seed and is not
equivalent to increasing `samples_per_prompt` in one run.

Ablation images 00000, 00001, 00002 correspond to the same AsynDM indices in
`metrics/gen_images.py` (use its `--samples_per_prompt N` for multiple passes).
Pixel comparison requires identical weights, prompts/object markup, seed,
precision, sampler settings, and mask processing: `original` matches `mean`,
`full_robust` matches `--attn_mask_threshold_type robust`. Other ablations
intentionally change masks. The reference CLI can also generate DM images;
those use a separate RNG stream and do not change the AsynDM stream.
`static_mask=1` and `sample.cfg=false` are rejected.

Optional `inference` overrides: `num_steps`, `guidance_scale`, `eta`, `item_k`,
`mask_thr`, `mixed_precision`, `save_attn_grids`, `attn_grid_every`,
`attn_grid_cell_size`. All other inference options come from the model config.
As in the reference CLI, defaults are `mask_thr=1.0`, `save_attn_grids=false`,
`attn_grid_every=5`, and `attn_grid_cell_size=192`, regardless of inherited values.
To compare another threshold, set `inference.mask_thr` here and `--mask_thr` in
the reference command. Attention grids use the existing sampler's raw/final maps
and can take substantial disk space; their indices match the saved images.

Optional `metrics`: `clip_model`, `qwen_model`, `device`. Model references default
to `logging.metrics_clip_model` / `logging.metrics_qwen_model` in the model config,
or the existing CLIP/Qwen defaults. Local model directories work offline.
`device=auto` uses the configured CUDA device when available, otherwise CPU.
Resolved evaluator settings are kept in `pipeline_config.logging` as
`metrics_clip_model`, `metrics_qwen_model`, and `metrics_device`; there is no
separate `metrics` section in `resolved_config.json`.

## Independent Components

Every `mask` value must be a JSON boolean. Omitted components default to false;
unknown keys are rejected. Processing order is fixed:

| Switch | Enabled behavior |
| --- | --- |
| `resize_before_threshold` | Threshold soft maps at 64x64 instead of 16x16. |
| `multiscale` | Fuse 16x16 and 32x32 maps with equal weight instead of using only 16x16. |
| `robust_threshold` | Median/MAD thresholds with standard-deviation fallback and flat-map rejection. |
| `hysteresis` | Grow high-confidence seeds inside the low-threshold candidate mask for 4 iterations. |
| `local_filter` | Require at least 3 active pixels in the 3x3 neighborhood, including the center. |
| `opening` | Apply 3x3 erosion followed by dilation. |
| `closing` | Apply 3x3 dilation followed by erosion. |

The switches do not silently enable each other:

- Without early resizing, fusion downsamples the 32x32 map to 16x16. With early
  resizing, both maps are resized to 64x64. Soft maps use bilinear interpolation.
- Without hysteresis, the robust binary mask is the high-threshold seed mask:
  `median + 1.5 * mask_thr * sigma`. With hysteresis the low threshold is
  `median + 0.5 * mask_thr * sigma`, matching current robust processing.
- With hysteresis but WITHOUT robust thresholds, seeds use the original
  `mask_thr * mean` threshold; candidates use that threshold minus
  `mask_thr * standard_deviation`. Flat maps are rejected in this mode.
  This makes hysteresis alone a meaningful, explicitly defined experiment.
- After thresholding/growth, binary masks are resized to 64x64 with nearest
  interpolation. Local filtering, opening, and closing always run at 64x64.
- Object overlap resolution and item_k priorities are unchanged.

All false gives `original`, directly using the existing `mean` inference branch
(including its floating-point reduction order).
All true gives `full_robust`, reproducing the existing robust branch. Otherwise
the name joins enabled components in the order above, e.g. `opening+closing` or
`resize+multiscale+robust_threshold`. `resize` abbreviates the first switch.
Morphology, thresholds and growth constants match current robust defaults and
are recorded in `mask_parameters`; this first version varies components, not
their internal hyperparameters.

## Run

From the repository root, after setting model paths in the JSON:

```bash
python -m experiments.mask_ablation.run --config experiments/mask_ablation/configs/full_robust.json --dry-run
python -m experiments.mask_ablation.run --config experiments/mask_ablation/configs/full_robust.json
```

Direct execution (including from an IDE) is also supported:

```bash
python experiments/mask_ablation/run.py --config experiments/mask_ablation/configs/full_robust.json --dry-run
```

From another working directory, use absolute paths to `run.py` and `--config`
(or paths relative to that working directory). No `PYTHONPATH` setting is needed
for direct execution. Paths inside the JSON remain relative to the JSON file.

`--dry-run` validates and prints settings without loading neural networks or
writing output. Model weights and source files are not fingerprinted.

`--stage` selects what to run:

- `all` (default): generate images, calculate CLIP/Qwen, and write summaries.
- `generate`: generate images without calculating metrics.
- `score`: calculate missing metrics for already generated images.
- `report`: rebuild JSON/CSV summaries from saved scores, without loading models.

Separate generation and scoring, or score a frozen run later:

```bash
python -m experiments.mask_ablation.run --config experiments/mask_ablation/configs/full_robust.json --stage generate
python -m experiments.mask_ablation.run --run-dir /path/printed/by/generation --stage score
python -m experiments.mask_ablation.run --run-dir /path/printed/by/generation --stage report
```

Generation completes before scoring starts, and SD is released before CLIP/Qwen
are loaded. CLIP and Qwen are loaded one at a time and reused across datasets.
Use one process per run, not `accelerate launch` with multiple processes.
A filesystem lock rejects concurrent writers for the same run; the operating
system releases the lock if a process exits or is killed.

## Results And Resume

```text
<output_root>/<model_label>/<automatic_experiment_name>/steps_<N>_samples_<S>_seed_<seed>/
  resolved_config.json
  status.json
  summary.csv
  metrics.json
  animal/
    generation.json
    00000_AsynDM.png
    ...
    scores.jsonl
    metrics.json
    attn_grids/       # optional
```

`model_label` is `base`, or the sanitized source experiment name for a checkpoint.
Directory names contain readable parameters, never hashes. N is the step count;
S is the samples per prompt. The signature remains inside the saved files and
includes the compact resolved settings (including dataset names and model paths),
not source code, library versions, model weights, or prompt contents. Changing
steps, sample count or seed creates a new directory; identical settings reuse it.
Other changed settings that resolve to the same name are rejected without
overwriting results; select another `output_root` for those runs. Existing
directories are not renamed; resume them via `--run-dir`.
The original model/experiment config is never overwritten.
New runs use schema version 4, with a new signature so previously generated
images cannot be silently reused with the corrected metric-generation protocol.
Start with `--config` for this behavior. Completed older runs can still be scored
or reported using `--run-dir`. Schema 1/2 generation keeps its original precision
context when resumed; incomplete schema 3 (batch-first) runs require a new run
with `--config`. `generation.json` records the prompts, seed, sample count and
round-major order.
No `provenance.json` or `source_snapshot.zip` is created. `resolved_config.json`
does not contain source hashes, library versions, or model fingerprints.

`scores.jsonl` stores one absolute CLIP or Qwen value per image, with
`image_index`, zero-based `prompt_index`, and zero-based `sample_index` (pass).
`image_index = sample_index * num_prompts + prompt_index`. Each dataset's
`metrics.json` stores dataset means and `clip_per_prompt` / `qwen_per_prompt`.
Dataset means average per-prompt means, after averaging that prompt's samples.
The root JSON/CSV summarize absolute scores per dataset; no baseline deltas are
computed and different datasets are not pooled together.

A repeated run skips complete image sets. An interrupted image set restarts at
its first prompt to preserve the continuous RNG stream. Existing partial scores
resume per image and metric; a truncated last JSONL line is discarded. If images
are missing but scores exist, the run is rejected to avoid mixing results.
Partial CLIP results remain saved if Qwen fails. `--stage report` rebuilds JSON/CSV
from the per-image scores without loading models.

Saved runs reject modifications to `resolved_config.json`, but no longer check
code, library versions, or model weights. Keep model files and prompt/object
markup unchanged while resuming an experiment. Use a different `output_root`
when changing them without changing configuration settings. For reproducibility,
keep track of code and environment versions yourself. Old-format saved runs
remain readable; their existing configs and auxiliary files are left untouched.
Exact pixel identity across different hardware is not guaranteed.
