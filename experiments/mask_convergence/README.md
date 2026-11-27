# Mask Convergence: Experiment A

Test whether repeated same-noise AsynDM passes stabilize the foreground mask.
No initial-mask perturbations and no experiment B. No training changes.

## Protocol

- Select the checkpoint in the preset. The current presets point to the
  attention-trained `coyo_30k optim` epoch-5 checkpoint (not a BG-mask model).
- One 50-step dynamic bootstrap per prompt/sample supplies the natural initial
  masks. Attention uses its final predicted object union; RMBG segments its final
  image, thresholds at native resolution, then resizes with nearest to 64x64.
- K=25 and K=50 start from the SAME M0 within each method. Attention and RMBG
  have their own natural M0, extracted from that same bootstrap. No synthetic masks.
- Every controlled pass restarts from the same initial noise. M(i-1) stays fixed
  inside the pass; the newly extracted M(i) becomes the next input. Extract M(i)
  even after the final pass. Attention comes from the last UNet evaluation,
  whereas RMBG comes from the decoded final image.
- N=30 is the maximum number of fixed-mask passes, excluding the bootstrap.
  Each chain stops independently, without stopping the other method/K/samples.
- Seeds are `(base_seed + source_prompt_index + round * source_set_size) % 2**32`.
  They do not depend on K, method, early stopping or selected prompt count.
  Prompt sets can reuse seeds. Rounds run in round-major order. This is a new
  experiment RNG protocol, not the legacy metric-image stream.
- Each pass resets both global RNGs and its torch generator. With eta>0 the
  Gaussian draw stream repeats within K, but different K grids are not
  time-aligned. Initial noise equality is checked across K and bootstrap.
- The first controlled pass of EACH chain is repeated once. Images, masks,
  starting noise and final generator state must match exactly, or the run fails.
  This verification adds K UNet calls; it is not counted as another pass.
  The existing eta/guidance/schedule defaults come from the model config.

## Stopping

`stopping.exact_patience=2`: two consecutive identical-mask transitions.

Approximate stopping requires `patience=5` transitions (six masks). EVERY pair
within that window must have IoU >= 0.99 AND changed-pixel fraction <= 0.001.
At 64x64, this allows at most four changed pixels per pair. Pairwise window checks
reject gradual drift that small adjacent changes alone would miss.
This is empirical stability, NOT a proof that future masks would remain close.

Exact cycles of period >=2 are detected after two complete repetitions including
the repeated endpoint. Returning to an earlier mask after a different mask already
blocks approximate stopping, even before the second full cycle is confirmed. Cycles are
reported but NOT called convergence and NOT stopped early; they continue to N.
Both-empty masks have IoU=1. Empty/full stable masks remain in results and are
flagged as degenerate, not treated as successful object localization.
The measured state is the foreground UNION actually controlling the schedule,
not separate object channels or continuous attention maps.

## Run

The preset selects four evenly spaced prompts from EACH of animal, drawbench and
coyo_test (indices 0,13,26,39 for a 40-prompt set), with two samples per prompt.
This is a pilot: 24 prompt/noise pairs and 96 chains. Its fresh-run maximum is
112800 UNet calls including bootstrap and repeat verification, before early stopping.
Image decoding, RMBG, report generation and quality scoring cost extra.
Model paths refer to the existing offline cluster copies; edit them if needed.

```bash
python experiments/mask_convergence/run.py --config experiments/mask_convergence/configs/bg.json
```

Default stage is `generate`: generate masks/images and build the report WITHOUT
loading CLIP/Qwen. Add `--dry-run` to print settings and the call budget without
loading weights or creating files. Direct execution and `python -m` both work.

All prompts and four samples per prompt instead of the pilot:

```bash
python experiments/mask_convergence/run.py \
  --config experiments/mask_convergence/configs/bg.json \
  --prompts-per-dataset 0 --samples-per-prompt 4 \
  --output-root /home/ergrishina_2/Diploma/results/mask_convergence_full
```

Optional quality scoring reuses the existing CLIP/Qwen evaluators:

```bash
python experiments/mask_convergence/run.py --run-dir /path/to/run --stage score
python experiments/mask_convergence/run.py --run-dir /path/to/run --stage report
```

`--stage all` generates, scores and reports. Resume with the same `--config` or
`--run-dir`. Overrides (`--steps-per-pass`, `--max-passes`, `--methods`, etc.) require
`--config`; frozen runs reject different settings. Change output_root for another
seed/subset/protocol. Settings signatures are internal only: NO hashes in folders.

## Files

```text
<output_root>/<model>/steps_25_50_maxpasses_30_optim/
  resolved_config.json, prompt_sets.json, status.json
  index.html
  summary.csv, summary.json        # stabilization/cycle counts per K/method/set
  chains.csv                      # per-chain stopping, degeneracy, cost
  transitions.csv                 # every measured M(i-1) -> M(i)
  quality.csv, quality_summary.csv, metrics.json
  bootstrap/<dataset>/<index>/
    image.png, last_attention.png, rmbg.png, bootstrap.json
  steps_25/<method>/<dataset>/<index>/       # also steps_50/
    masks/000.png ... 030.png      # lossless 64x64 binary masks; M0 included
    images/001.png ...            # selected checkpoints + actual last pass
    chain.json                    # atomic pass checkpoint, stopping and seed
    scores.json                   # optional per-image CLIP/Qwen cache
  diagnostics/steps_25/<method>/<dataset>/
    00000.png                     # all masks, changes, selected images
    00000_distances.png            # transition curves and all-pairs 1-IoU
```

Mask PNGs are small and essential for exact comparisons/resume. No NPZ, float
archives, rng.pt, source snapshots or step-by-step denoising traces are saved.
Only passes 1,2,5,10,20,30 and the actual final pass retain full-size images.

Open index.html locally. For late-pass quality means, only chains that actually
reached that pass are included; coverage is reported. Beware survivor bias.
Final-image means have VARIABLE budgets. Early-stopped outputs are not duplicated
as unobserved later passes. Per-prompt means are formed before dataset means.

Each committed pass can resume directly from its saved mask. One bootstrap is
recomputed for a sample with pending chains to recover/check the common noise and
M0 without storing generator tensors. Saved bootstrap image/masks must match.
Completed samples require no model calls. Missing committed files are rejected;
uncommitted pass artifacts can be deterministically overwritten after interruption.
Do not change model weights/runtime while resuming. GPU execution must be checked
for deterministic repeatability on the target cluster, not assumed from a seed alone.

## Cumulative intersection and parallel generation

`rmbg_intersection` and `last_attention_intersection` are separate trajectories:
`M_i = M_(i-1) & prediction_i = M0 & prediction_1 & ... & prediction_i`.
The prediction is obtained from that trajectory's own new image/attention, not
copied from the ordinary replay trajectory. M0, initial noise and the within-K
random stream match the corresponding ordinary method. Intersections are of
foreground unions, not per-object identities. A pixel rejected once cannot return.
This measures persistent support, not a calibrated confidence or ground truth.

The masks shrink monotonically. Under deterministic inference this eventually
stabilizes on the finite binary grid, possibly at an EMPTY or incomplete mask;
30 passes are not a general bound. Existing stopping thresholds are unchanged.
Compare CLIP/Qwen and foreground retention as well as stopping time.

The new preset compares all four methods at K=25/50 using two worker processes:

```bash
python experiments/mask_convergence/run.py \
  --config experiments/mask_convergence/configs/intersection.json \
  --gpu-ids 0 1 --stage all
```

Allocate two GPUs to ONE Slurm task and launch once with `python`, not torchrun
or accelerate launch. `--gpu-ids` indexes GPUs visible to the job, respecting
CUDA_VISIBLE_DEVICES (including UUIDs). Each worker loads its own SD/RMBG models.
Without explicit IDs, two workers require two visible GPUs; with no CUDA, workers
can run on CPU. `--gpu-ids 0` selects one worker. Explicit `--gpu-ids 0 0` shares
one GPU, with extra VRAM use and no speedup guarantee. `--cpu-threads` controls
compute threads per process; this does not allocate CPUs from Slurm.

Whole prompt/seed cases are sharded across workers; all K/methods and the bootstrap
for a case belong to one worker. Passes within a chain remain sequential.
Worker output is appended to `logs/worker_0.log`, etc. The parent alone writes
the report and scores images after all generation workers exit and release VRAM.
A worker failure stops the other workers and preserves committed passes for resume.

```bash
python experiments/mask_convergence/run.py --run-dir /path/to/run --gpu-ids 0 1
python experiments/mask_convergence/run.py --run-dir /path/to/run --stage score
```

Execution options (`parallel` in the input config and CLI worker/GPU/thread flags)
are recorded in status.json, not the scientific config signature. They may change
on resume; with --run-dir specify them again (default: one worker). Use equivalent
GPU hardware/software when exact reproducibility across worker assignments matters.

Intersection runs have the folder suffix `_intersection`, keeping old runs intact:
`steps_25_50_maxpasses_30_optim_intersection/steps_25/rmbg_intersection/...`.
Old configs and frozen runs keep their original method names, folders and signature.
The new full-comparison preset has 192 chains; previous pilot counts above refer
to the two original methods only. No hashes are added to directory names.

Intersection chains additionally save small 64x64 PNGs in `predicted_masks/` before
intersection. `masks/` contains the actual cumulative masks used by the next pass.
Resume verifies their recurrence. The area plots show both predictions and retained
masks. CSV records include retained_initial_fraction, added/removed pixels,
predicted_foreground_fraction and discarded_prediction_fraction (fraction of ALL
4096 pixels). Empty M0 has undefined retention (null), not 100%.
Reports also include ever_degenerate, first_empty_pass and stable_nondegenerate.
No new NPZ or RNG archives are saved. Quality scoring still uses the existing
CLIP/Qwen evaluators, saved checkpoints and per-prompt/sample averaging.
