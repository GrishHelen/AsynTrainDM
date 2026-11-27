# Mask Replay

Inference-only experiments, separately runnable on a base SD model or a fine-tuned
checkpoint. Each model produces its own first-pass image; masks are not shared
between model runs. No training is performed. Attention masks can use the original
`mean` processing (default) or the `optim` preset.

## Methods

- `original`: the AsynDM sampler with dynamic cross-attention masks, using the
  configured `mean` or `optim` processing.
- `rmbg`: segment the preceding image with RMBG-2.0 and rerun AsynDM using a fixed
  binary foreground mask, starting from the original noise stream.
- `last_attention`: union the last predicted per-object masks from the preceding
  pass and rerun with that fixed foreground mask and the same noise stream.

`num_replays` is the number of repeats AFTER `original` (default 1, minimum 1).
Thus `num_replays: 3` means four passes per chain. Additional outputs are named
`rmbg_replay_2`, `rmbg_replay_3`, `last_attention_replay_2`, etc. Each output is
saved and scored, including intermediate repeats. The original method names
continue to mean replay 1, preserving historical runs and their signatures.
The RMBG and attention chains evolve independently from the shared first pass.

White/1 means foreground, not background. All foreground uses `inference.item_k`
(0.7 in the examples); background uses the linear schedule. The same common
coefficient is used for all objects in `original`, making its union comparable
to RMBG. This intentionally overrides any per-object priorities in prompt files.
Per-object masks remain visible in the PNG traces; numerical mask arrays are not saved.

The first pass is shared by the two replay methods. Every replay restarts from noise,
not from the first image's VAE latent: this is not img2img. No image or mask is
selected using its metric score; even empty/full RMBG masks are kept and flagged.

## Optim Masks

`optim` is the mask-ablation combination `resize+robust_threshold+hysteresis+local_filter`:
16x16 attention, bilinear resize to 64x64 before thresholding, robust median/MAD
thresholds (std fallback), four hysteresis growth steps, and a 3x3 local-support
filter. No multiscale fusion, opening or closing. The numerical implementation
lives in the main project, not in the experiment runner.

Set `inference.attn_mask_threshold_type` to `optim`, or use the dedicated configs:

```bash
python experiments/mask_replay/run.py --config experiments/mask_replay/configs/base_optim.json
python experiments/mask_replay/run.py --config experiments/mask_replay/configs/bg_optim.json
```

The original `base.json` and `bg.json` retain `mean` masks. The mode is part of the
run signature, so optim runs have separate output directories. It is also shown
in the console, HTML report and top-level metrics/summary files. Existing
mask-ablation run names are unchanged.

In optim runs, `original` uses dynamic optim masks. RMBG segments the preceding
image in its chain and supplies the fixed mask for the next pass; the attention
chain uses the preceding pass's final optim union. All replay passes also compute optim attention
for visualization and the next attention replay. These predictions DO NOT replace
the fixed mask within the current pass; the mask changes only BETWEEN passes.

## Run

Edit the paths in `configs/base.json` and `configs/bg.json`. For another fine-tuned
model, set `model_config` to its training config and `checkpoint` to its state dict.
The config supplies the SD model path, LoRA architecture and sampling defaults.
`checkpoint: null` explicitly disables checkpoint loading, even when the source
training config names a checkpoint. For a fair base/bg comparison, use the same
source config and inference overrides in both experiment JSON files.

```bash
python experiments/mask_replay/run.py --config experiments/mask_replay/configs/base.json --dry-run
python experiments/mask_replay/run.py --config experiments/mask_replay/configs/base.json
python experiments/mask_replay/run.py --config experiments/mask_replay/configs/bg.json
```

`python -m experiments.mask_replay.run ...` is also supported. Direct execution
works from other working directories when the script/config paths are absolute.
Relative paths inside a config are relative to that JSON file. Use one process
per experiment. The current AsynDM implementation requires CFG and 64x64 latents.

RMBG-2.0 requires approved Hugging Face access and authentication. Use the existing
HF login or `HF_TOKEN`; tokens are not written into experiment configs. For an
offline cluster, set `rmbg.model` to the local RMBG-2.0 directory. Set `rmbg.device`
to `cpu` to run segmentation on CPU, or leave `auto` to use the SD device.
`metrics.clip_model` and `metrics.qwen_model` accept local directories too.

## Stages And Resume

```bash
python experiments/mask_replay/run.py --config experiments/mask_replay/configs/bg.json --stage generate
python experiments/mask_replay/run.py --run-dir /path/printed/by/generation --stage score
python experiments/mask_replay/run.py --run-dir /path/printed/by/generation --stage report
```

- `all` (default): generate all images and diagnostics, release SD/RMBG, score
  CLIP and Qwen, write summaries and the local HTML viewer.
- `generate`: images and diagnostics only; writes the viewer with pending metrics.
- `score`: existing images only. Missing per-image scores resume without reloading SD/RMBG.
- `report`: rebuild JSON/CSV summaries and the viewer from saved scores; no models.
- `--dry-run`: validate paths/settings without loading models or writing output.

A run directory is `<output_root>/<model_label>/steps_<N>_replays_<R>_<mask_mode>[_budget]/`.
N is the number of steps per pass; R excludes the first pass. Changing either
parameter creates a separate directory, even when the total budget is unchanged
(e.g. 25 steps / 3 replays vs 50 steps / 1 replay both cost 100 calls per final chain).
`mask_mode` is `mean` or `optim`; `_budget` is added when the control is enabled.
No hashes are used in directory names. The signature stays inside saved files
only, to validate settings and scores. Repeating identical settings reuses the
same directory and resumes missing work. If other settings differ (e.g. seed,
sample count or selected methods), the run refuses to overwrite that directory;
choose another `output_root` for the different experiment.
Existing directories are not renamed or discovered automatically by
`--config`; resume or score them with `--run-dir /path/to/the/old/directory`.
The naming change does not alter saved config signatures or generated images.
The resolved config and prompt/object markup are frozen. Resume with `--run-dir`
to avoid dependence on subsequently edited source configs or prompt files.
Fully completed datasets are skipped without loading models. Within an interrupted
dataset, completed samples keep their files, but their original passes are recomputed
without image decoding, diagnostics or file writes to restore the continuous RNG stream.
This costs denoising time on resume but needs no saved generator states. An interrupted
sample (all its chains and the control) is regenerated from its start. Existing
scores plus missing generation artifacts are rejected to prevent mixed results.
Do not modify saved configs or model weights while resuming. Historical library
versions, model weights and source code are not fingerprinted or snapshotted.

## Noise And Metrics

With `samples_per_prompt: 4`, each dataset is traversed four times in round-major
order. A single generator is seeded once per dataset and advanced ONLY by the
original passes. Each replay uses a clone of the state before that sample's
original pass, reproducing initial noise AND the per-step Gaussian draws when
`eta > 0`. The initial tensors and final RNG states are checked for exact equality.
Every repeat uses the SAME state before that sample's original pass, not the state
after the preceding repeat. Replay does not advance or reseed the original generator for subsequent prompts.
Different masks still produce different latent trajectories, as intended.

Metrics reuse the CLIP/Qwen evaluators, score storage and aggregation from
`mask_ablation`; masks use the main sampler's selected processing. Scores are computed per
image, averaged over the four rounds per prompt, then averaged over prompts.
CLIP and Qwen remain separate. Models are loaded one at a time for scoring, with
each evaluator reused across all methods/datasets. Results are saved and printed.

The `original` images match `metrics/gen_images.py` when checkpoint, prompt order,
seed, common `item_k`, mask threshold, precision and all sampling settings match
on the same deterministic runtime. Overrides here can intentionally differ from
the old CLI configuration, especially its prompt-specific `item_k`.

## Equal Denoising Budget

Run each pass at N steps, with R repeats after the original, and add a dynamic-mask
control at `(R + 1) * N` steps. `--num-steps` sets N, `--num-replays` sets R.
For example, four passes of 25 steps vs one pass of 100 steps:

```bash
python experiments/mask_replay/run.py \
  --config experiments/mask_replay/configs/bg_optim.json \
  --compare-budget \
  --num-steps 25 \
  --num-replays 3 \
  --replay-methods rmbg last_attention \
  --mixed-precision no \
  --seed 1234 \
  --samples-per-prompt 4 \
  --datasets animal drawbench coyo_test \
  --no-traces \
  --output-root /home/ergrishina_2/Diploma/results/mask_replay_budget
```

Add `--dry-run` to validate without loading models or writing files. All command
line overrides require `--config`; `--run-dir` resumes the frozen settings and
rejects overrides. Use the usual `--stage generate`, `score`, or `report` to
split work into jobs. `all` generates, scores CLIP/Qwen and writes reports.

The same options also accept `--mask-type mean|optim` and `--item-k FLOAT`.
Alternatively, set these fields in an experiment JSON (alongside model paths etc.):

```json
{
  "compare_budget": true,
  "num_replays": 3,
  "replay_methods": ["rmbg", "last_attention"],
  "inference": {"num_steps": 25, "attn_mask_threshold_type": "optim"}
}
```

Multiple replays also work without `compare_budget`; only the dynamic control is
omitted. Changing N or R changes the run signature and output directory. Omitting
`num_replays` or setting it to 1 retains old experiment identities and behavior.

| Output method | Denoising passes | Total CFG-batched UNet calls per final image |
| --- | --- | --- |
| original | 25 | 25 |
| rmbg / last_attention | 25 + 25 | 50 |
| rmbg_replay_2 / last_attention_replay_2 | 25 + 25 + 25 | 75 |
| rmbg_replay_3 / last_attention_replay_3 | 25 + 25 + 25 + 25 | 100 |
| original_budget | dynamic attention, one pass of 100 | 100 |

Compare the FINAL replay of each chain to `original_budget`, not to `original`,
for equal denoising budget. Earlier repeats are scored to track quality vs pass
count, but have smaller budgets. An RMBG chain additionally needs one segmentation
per replay. The first pass is shared, but its cost is included in EACH alternative.
With M replay methods, the whole run costs `N * (1 + M*R + (R+1))` UNet calls per
prompt/sample when the control is enabled: 275 in this example, or 200 with only
`--replay-methods last_attention` (which never loads RMBG). Saving/scoring intermediate
images does not require additional denoising passes.

The control clones the generator state BEFORE each original sample. Exact initial
noise equality is checked for every output. Only the N-step original advances
the continuous dataset RNG stream, including on resume. The `(R+1)*N`-step control has
a different time grid and consumes more random draws; its final RNG state is
NOT expected to match the replay's. Changing N in separate jobs changes how much
noise the original stream consumes; equal seeds do not ensure paired initial
noise after the first image. Noise pairing is guaranteed within this joint run,
not across separate experiments with different N. Changing only R keeps the
original stream unchanged.

This equalizes UNet calls with identical CFG and precision, not FLOPs or wall
time. Replay also decodes its first image; RMBG adds segmentation. Use identical
precision for Base and BG (the example sets `no`), resolution, device and other
sampling parameters. Disable traces to avoid intermediate VAE decoding overhead.

`summary.csv`, top-level `metrics.json`, `index.html` and console output include
the budget. `mean_generation_seconds` is the mean summed sampler time, including
final VAE decode/PNG saving and RMBG prediction where used. It includes the first
pass and ALL preceding repeats for replay, but excludes model loading, prompt encoding, comparison/trace
grid saving and metric scoring. CUDA is synchronized around timed stages; first
samples may include warmup. `timed_images` reports coverage; old runs without
timings show no time estimate. This is not total job latency or a rigorous
equal-wall-time benchmark. Per-sample stage timings are in `sample.json`.

Each dynamic column displays its OWN last attention mask, not a fixed mask.
The mask-over-source-image row uses the immediately preceding image in that chain
for each replay (the original image for replay 1 and for dynamic columns).
Keep budget runs in a separate output root from historical three-method runs;
the `analyze_results.py` mean/optim plots below target that historical protocol,
not budget comparisons or multi-replay chains. Use the run's `index.html`,
`summary.csv` and `metrics.json` for these experiments. Reports include `replay_index`,
`mask_source_variant`, cumulative `passes`, `total_unet_calls` and `segmentation_calls`.

## Files And Viewing

```text
<output_root>/<model_label>/steps_<N>_replays_<R>_<mask_mode>[_budget]/
  resolved_config.json         # settings; dataset names only
  prompt_sets.json             # actual prompts and object markup
  status.json
  index.html                  # open locally in a browser, no server needed
  summary.csv                 # one row per method/dataset
  metrics.json                # means and per-prompt scores for all methods
  original/                   # also rmbg/ and last_attention/
    summary.csv
    metrics.json
    animal/                   # also drawbench/, coyo_test/ if selected
      generation.json
      00000_AsynDM.png
      scores.jsonl
      metrics.json
  diagnostics/animal/         # also drawbench/, coyo_test/
    comparisons/
      00000.png               # all final images, masks and overlays for this sample
      00001.png
    00000/
      sample.json             # full prompt, round, checks, mask areas/warnings
      rmbg_native.png         # binary mask at image resolution
      original_trace.png      # also rmbg_trace.png, last_attention_trace.png
```

Image index is `round_index * number_of_prompts + prompt_index`, both zero-based.
For 40 prompts, 00000 and 00040 refer to the same prompt in rounds 1 and 2.
There are three final images per prompt/round, not four images per method pass.

The tree above shows the default one-replay run. With multiple replays, each
additional variant has its own image/score directory and trace PNG; the control
uses `original_budget/`. Each comparison PNG includes all passes. Additional native
RMBG masks are `rmbg_replay_2_native.png`, etc.; no tensor archives are saved.
`sample.json` records each replay's source variant and per-pass sampler/segmentation
times, plus cumulative time including all its dependencies. Resume requires all
configured intermediate outputs, not just the final image.

In `index.html`, final thumbnails link to full images. Each sample also links to
`diagnostics/<dataset>/comparisons/<index>.png` and each method's trace. Full prompt text is retained.
All comparisons for a dataset share one directory; sample metadata and traces remain
in numbered directories. Existing runs with `<index>/comparison.png` are still
recognized by resume and reports; new comparisons use the grouped layout.
In a comparison PNG, the original column shows its LAST predicted attention union,
not a mask fixed throughout that original pass. The replay columns show the masks
actually held fixed throughout those passes.

Trace columns use 1-based denoising step numbers (default every 5, including first/last).
Rows show decoded next latents, predicted clean image, raw attention for each object,
newly predicted per-object masks, the foreground mask USED for that update, and
input timesteps. The new attention masks are diagnostic only during replay and
do not replace the fixed mask. Used and newly predicted masks can differ even in
the original pass because mask updates affect subsequent denoising updates.
Noisy latent previews are not final-image quality estimates; use the predicted
clean row and the saved final images for visual interpretation.

No `*_trace.npz`, `masks.npz`, `rng.pt` or `*_mask.png` files are written or required
to resume or score a run. These files can also be removed from historical runs.
The native-resolution `rmbg_native.png` is retained. Applied masks are shown in
the comparison PNGs and the traces. Noise/state equality is still checked in memory.
The retired `visualization.save_tensors` option is accepted in old configs but ignored.
Use `--run-dir` for existing runs; do not edit their frozen `resolved_config.json`.

Diagnostics increase decoding time and disk use. Increase `visualization.every`
or set `enabled: false` to omit traces. Final comparisons, native RMBG masks and
metadata are still retained. These visualizations are built-in experiment diagnostics.

## Compare Saved Runs

Build analysis tables and plots without loading models, decoding images or
changing source results:

```bash
python experiments/mask_replay/analyze_results.py \
  --source ../results/experiments/mask_replay \
  --output ../analysis/mask_replay
```

The source must contain completed runs with one run per model/mask mode. An
`optim` run requires a matching `mean` run. Frozen prompts, sampling settings,
per-image score coverage and agreement with saved summaries are checked before
analysis. Non-mask configuration differences within a mean/optim pair are rejected.

Outputs include `mask_replay.xlsx`, CSV tables, `absolute_scores.png`, and four
comparison directories, each containing detailed and aggregated plots/tables:

- `replay_vs_original`: each replay vs its own model/mode's first pass.
- `optim_vs_mean`: optim vs mean for the same model and method.
- `vs_mean_original`: all variants vs original + mean of their own model.
- `vs_base_mean_original`: all variants vs the single common Base + mean + original
  baseline, including comparisons across models. Available when a checkpoint-free
  mean run is present; multiple such runs are rejected as ambiguous. Tables record
  `baseline_model` explicitly. Precision differences are noted on these plots.

`absolute_scores_mean_across_datasets.png` shows absolute CLIP and Qwen means in
separate panels, with equal weight for each dataset. The underlying values are
saved in `absolute_mean_across_datasets.csv` and the identically named Excel sheet.
The original per-dataset `absolute_scores.png` is retained.

Plots use percentage changes, descending ranks per panel, and 95% paired
prompt-bootstrap intervals (20,000 draws, seed 20261010). All samples of a prompt
stay together during resampling. Bold entries improve both metric means on all
datasets; this does not indicate statistical significance. No multiple-comparison
correction is applied. Aggregates give equal weight to datasets/metrics;
`QWEN+CLIP` is descriptive, not a calibrated quality measure.

`analysis_settings.json` records the analysis protocol and source checksums.
The analysis stays separate from legacy training tables with different sampling
protocols. Cross-model rankings need care if numerical precision differs, and
replay costs two denoising passes rather than one. Each model/mask mode produces
its own first-pass image and replay mask, so optim is a pipeline comparison,
not an isolated replacement of a fixed mask on an identical first image.
