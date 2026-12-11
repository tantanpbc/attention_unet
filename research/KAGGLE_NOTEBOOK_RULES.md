# Rules for Kaggle notebooks

A Kaggle session runs where nobody can step in, so every notebook is treated as production code shipped
untested: it must work the first time, fail fast if it cannot, and leave everything needed to analyse it.

## 1. Code and notebook layout

- Keep code lean: no dead code, no duplicated blocks, no API added "for later".

## 2. Inputs

- **Find data by content, not by path.** Mount points change (`/kaggle/input/<slug>`,
  `/kaggle/input/datasets/<user>/<slug>/...`). Search `/kaggle/input` for a file you know is there, with a bounded
  depth. Assert the expected files and columns at load time, with a message saying what to re-upload.
- **Kaggle attaches inputs at their latest version only.** You cannot attach an older version of a dataset or notebook
  output, or several shards of one notebook. Anything a later run needs (caches, checkpoints, shard outputs) must be
  downloaded and uploaded as a version of one dataset.
- **Uploading a dataset:** use one flat zip per dataset, named after the dataset (`buildings.zip`, never `data.zip`).
  Each new zip replaces the previous one and is uploaded as a new version.
- **Never put `.gz`, `.npz` or nested zips inside an upload.** Kaggle unpacks them, and code that looks up the
  original name then fails. Ship plain files (`.npy`, `.csv`, `.json`) and plain folders.
- `/kaggle/input` is a network drive: read each file once. For images, decode once into `.npy` memmaps with many
  threads. Do not decode the same files every epoch.
- Inspect any downloaded checkpoint before loading it: read the safetensors header, or unpickle with stub classes.
  Then load with `strict=True` and `weights_only=True`. Check pretrained weight names against the exact library
  version Kaggle has installed.

## 3. Outputs

- **Every notebook output is one or more zip files, and nothing else, data notebooks included.** A folder left in
  `/kaggle/working` means a stopped run and a rerun. Before handing a notebook over, grep every write to the output
  directory and check that each one is a `.zip`.
- `results.zip` holds everything needed to analyse the run without the pasted log:
  - the notebook log (the main log mirrored to a file, plus every worker's log);
  - result JSON, config, and the code as run;
  - out-of-fold predictions, and per-arm predictions under `extra/`;
  - trained weights a later run can reuse.
  It is written in a `finally` block, so a crash still leaves it.
- Write zips file by file from disk with streaming `zipfile`. Never build an archive in memory. Store large binaries
  instead of deflating them. Check free disk and RAM first: a zip that overflows memory loses the whole run's output.

## 4. Run length

1. **The only hard limit is the 12 h Kaggle session.** 2–3 h is a preference, to save GPU quota. It is not a target.
2. **Train as much as the model needs.** Steps, epochs, seeds and folds are set by data size and convergence, and the
   plan says why. Never cut training to fit 2–3 h.
3. **Never pad either.** No filler seeds or jobs, and no stretched schedules to fill 10–12 h.
4. **Try to reach 2–3 h by making each stage faster, never by training less:**
   - Cache preprocessing in a CPU notebook's output, uploaded as a dataset that GPU runs copy. Key the cache by a hash
     of the code and constants that build it, so a stale cache is rebuilt, never silently reused.
   - Put data on the GPU when it fits in VRAM.
   - Overlap CPU stages (evaluation, decoding, reports) with GPU training. Score each arm as soon as its jobs finish,
     and start the next GPU stage as soon as its inputs exist.
   - Keep every CPU core busy. Interleave network-bound and CPU-bound work in data notebooks, and leave cores free to
     feed the GPU workers.
   - Remove host syncs from the training step: `.item()`, `float(tensor)`, `bool(tensor)`, `torch.nonzero` and
     `torch.tensor(..., device="cuda")` in the middle of a step. Avoid Python loops of small kernels. Each sync makes
     the GPU wait for the CPU. When one task's step is several times slower than another's and GPU use sits at 40–60%,
     this is the usual cause. Log loss parts as GPU tensors and read them only on log lines.
5. **The run shows whether training was enough.** Every fold job logs a held-out loss curve. The run ends with one line
   per model: where the minimum fell, and whether the loss was still falling. The next version sets its steps from
   those lines.
6. **Guards are guards.** Time budgets and projection asserts sit near the limit (about 11.5 h) and only catch hangs
   or bad estimates. They never stop planned training or silently drop a fold.

## 5. GPU notebook contract (Kaggle T4 ×2)

1. **Both T4s work in parallel the whole time.**
   - Independent jobs run as `subprocess.Popen` workers, one per GPU, each with its own `CUDA_VISIBLE_DEVICES`. One
     model on both GPUs uses `torchrun`/DDP.
   - CPU work inside a GPU notebook is rewritten in torch, overlapped with GPU work, or moved to a CPU notebook.
   - The plan shows a per-GPU timeline: what each card does, for how many minutes, and any idle gaps.
2. **The visible log shows the run is alive.**
   - The main process streams every worker's log into the notebook output at least every 60 s, with prefixes
     `gpu0 |` and `gpu1 |`. A bare `p.wait()` that prints worker logs only at the end is forbidden.
   - Every stage longer than about 2 min prints done/total, elapsed time and a projected finish at least every 5 min.
   - For a single long library call (a GBDT fit, a foundation-model predict), turn on its verbose output and run a
     heartbeat thread.
3. **No GPU waits for the other.**
   - Share jobs and items through a queue: claim files with `O_EXCL`, or a central job queue. Never use a fixed
     `rank::world` split, because two T4s in one session can differ by about 17% on equal work. Order jobs
     longest-first.
   - Put no barrier or all-reduce after a variable-length loop. Give a DDP process group a `timeout=` of hours (the
     NCCL default of 10 min once killed a 7.5 h run at its final barrier).
   - A failing worker kills the others. Main still packages whatever predictions exist.
- Kaggle T4 ×2 has only 4 CPU threads. Estimate CPU stages with 4 threads, and remember that two trainings share
  them.
- Pass config to workers as a plain dict. A dataclass defined in `__main__` does not unpickle.
- Size training VRAM before the hand-over:
  - leave at least 30% headroom, and use gradient checkpointing if needed;
  - log the per-job peak memory;
  - run `gc.collect()` then `torch.cuda.empty_cache()` between jobs in one process.
- Assert the accelerator at the top of a GPU run.

## 6. Fail fast: the toy pass

- **Every run first executes the whole real code path at trivial settings.** That means every branch through to the
  written submission and `results.zip`: training, prediction, decoding, selection, reports and log f-strings. A fault
  then shows in minute 3, not after hours of training (one run trained 2.5 h, then crashed in a log f-string before
  writing the submission).
- The toy covers every input regime (one item per family or kind), not just the first N items.
- After the toy, project the full run's time from the measured per-step cost and assert it fits the session. Launch
  the full pass right away; do not wait for the toy to be scored.
- When the training loop is refactored, check a numeric reference: the first-step losses must match the previous code
  on the same seed.
- Asserts and automatic early exits sit right after the toy. A dead run must end the session, not idle in it.
- Every slow stage has a wall-clock guard near the session limit. A wrong cost estimate must degrade into less output,
  never a dead run.
- Before shipping a fix, replay it against the exact log that motivated it.

## 7. Environment traps

- **Installing packages can break preinstalled torch kernels.** Install with a constraints file that pins the
  preinstalled `torch` / `torchvision` / `torchaudio`, assert they are unchanged, and smoke-test each GPU in a fresh
  process.
- No `loky` or spawn pools from notebook cells: loky cannot unpickle cell code. A `multiprocessing` fork pool over
  module-level pure-numpy functions works. Fork the pool before starting threads or OpenMP work, and flush stdout first.
- GBDT feature names must match `\w+` (LightGBM rejects `[ ] { } " : ,`, XGBoost rejects `[ ] <`). Assert this in
  the feature builder.
- Train and submit notebooks attached to one Kaggle notebook overwrite each other's outputs.
- Never guess a foundation model's cost on CPU: measure it in the toy pass.

## 8. Before every hand-over

- [ ] Run `ast.parse` and `pyflakes` on every changed file and on the concatenated notebook cells (one namespace).
- [ ] After changing a return signature or renaming a dict key or string, grep every call site.
- [ ] Dry-run the pipeline locally on real data samples with the model faked (CPU, cuda calls stubbed). Keep the check
      short: nothing heavy runs locally.
- [ ] Rebuild the notebooks, and check that the embedded modules match `src/`.
- [ ] Check that every output is a `.zip`
- [ ] Write a time, RAM, VRAM and disk plan per stage, with the longest silent gap stated.
- [ ] Write the hand-over settings: accelerator, internet on or off, input datasets and their versions, the mode
      variable, expected runtime, and the log lines to check.
