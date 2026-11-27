# Paper Data Collection Guide (RTX 5060 Ti Machine)

This guide provides the exact steps to collect all empirical benchmark and training telemetry data for **Section VI** (**Tables II–V** and **Figures 2–3**) on the **RTX 5060 Ti (16 GB)** workstation, matching the data collected on the **RTX 5090** workstation.

> **Important Rule Before Benchmarking**  
> Wait until `train_curriculum` (`9x9 -> 13x13 -> 19x19`) has **completely finished** and the GPU/CPU are idle (no competing background jobs). Running `benchmark_paper.py` on an idle machine avoids CPU/GPU contention and ensures all three stage checkpoints (`policy_value_net_best_9x9.pth`, `policy_value_net_best_13x13.pth`, `policy_value_net_best_19x19.pth`) and full training logs are present.

---

## Prerequisites: Pull Latest Code

On the RTX 5060 Ti machine, pull the latest repository state so you have the latest `OceanGo.py`, `benchmark_paper.py`, and this guide:

```bash
git pull
```

---

## Step 1 — Activate Virtual Environment & Verify Checkpoints

Activate your Python virtual environment and run `policy_print.py` to confirm all checkpoints are intact:

**Windows (Command Prompt):**
```cmd
call .venv\Scripts\activate.bat
python policy_print.py --save-dir checkpoints
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
python policy_print.py --save-dir checkpoints
```

**Linux:**
```bash
source .venv/bin/activate
python policy_print.py --save-dir checkpoints
```

Checklist before proceeding:
- Confirm `policy_value_net_best_9x9.pth`, `policy_value_net_best_13x13.pth`, `policy_value_net_best_19x19.pth`, and `policy_value_net_iter_*.pth` all report **`HEALTHY (finite)`**.
- Confirm your training logs (`curriculum_console.log` and/or `logs_*.log`) exist in the repository root so the `logs` suite auto-detects them.

---

## Step 2 — Run Paper Benchmark Suites (`benchmark_paper.py`)

### Recommended Command for RTX 5060 Ti (5 Suites: Tables II–V + Logs)

Because the RTX 5090 machine already ran the 300-game **Table VI** (`arena`) symmetry/subtree-reuse matches, run the 5 suites covering hardware, engine, IPC/SGD throughput, cross-board transfer, and training logs:

```bash
python -u benchmark_paper.py --suite hw engine ipc transfer logs
```

*(If you only want systems throughput + training curves and wish to skip `transfer`, run `python -u benchmark_paper.py --suite hw engine ipc logs`.)*

### Full RTX 5090-Parity Command (All 6 Suites, Including Table VI `arena`)

If you want to run the exact same full 6-suite evaluation that was run on the RTX 5090:

```bash
python -u benchmark_paper.py
```

### What Each Suite Collects
- `hw` → **Table II**: OS, CPU brand/workers, GPU/VRAM/precision, RAM, and backbone parameter count (`18x256` / `15x192`, auto-detected from checkpoints/logs).
- `engine` → **Table III**: Legacy V1 (`deepcopy` + DFS) vs. OceanGo V2 (Zobrist + Bitmasks) ply/s speedup and `float32[18,N,N]` vs. `uint16[N,N]` replay buffer RAM compression across `9x9`, `13x13`, and `19x19`.
- `ipc` → **Table IV**: Pipe-Pickled Queue vs. Zero-Pickle `SharedMemory` + Playout Caps (`games/s`, `evals/s`, effective `sims/s`) and SGD training throughput (`steps/s`, `samp/s`) on `9x9` and `19x19`.
- `transfer` → **Table V**: Zero-shot `9x9 -> 13x13` and `13x13 -> 19x19` vs. Random Init, plus Stage Progression Arena (`Trained 13x13 vs Zero-Shot 9x9`, `Trained 19x19 vs Zero-Shot 13x13`).
- `arena` → **Table VI** *(optional on 5060 Ti)*: 100-game `8x` D4 symmetry ensembling (`100` & `400` sims) and `600` sims + subtree reuse vs. `200` sims no reuse.
- `logs` → **Section VI-C & Fig. 2**: Structured training telemetry parsed from `curriculum_console.log` and `logs_*.log`.

### Notes & Useful Flags
- `benchmark_paper.py` automatically creates `paper/` locally (which is gitignored) and writes:
  - `paper/benchmark_results_<machine_slug>.json`
  - `paper/benchmark_report_<machine_slug>.md`
- If you run suites in separate commands, `benchmark_paper.py` merges new suite results cleanly into the existing JSON file.
- Optional sanity check before the full run (~1–2 min):
  ```bash
  python -u benchmark_paper.py --quick --suite hw engine ipc logs
  ```
  *(Always re-run **without** `--quick` for final paper numbers so `Last Run Quick Mode` is `False`.)*
- Optional overrides if needed: `--save-dir <dir>`, `--log-file <path>`, `--workers <N>`.

---

## Step 3 — Verify Output Against RTX 5090 Reference

Open `paper/benchmark_report_<machine_slug>.md` and verify:
1. Header shows `Last Run Quick Mode: False` and each executed suite is marked `full` (e.g., `hw`: `full`, `engine`: `full`, `ipc`: `full`, `transfer`: `full`, `logs`: `full`).
2. **Table II Row: Hardware Profile** shows your Ryzen CPU, worker count, `NVIDIA GeForce RTX 5060 Ti`, `bfloat16 + contiguous`, RAM, and backbone (`18x256` or `15x192`).
3. **Table III** has all three rows (`9x9`, `13x13`, `19x19`).
4. **Table IV** has both `9x9` and `19x19` rows using your trained `policy_value_net_best_9x9.pth` and `policy_value_net_best_19x19.pth`.
5. **Table V** *(if `transfer` was run)* has all 4 matchups populated.
6. **Section VI-C: Parsed Training Log Telemetry** has all 3 stages (`9x9`, `13x13`, `19x19`) with completed iterations, total games, wall hours, `games/s`, avg length, resign/false-resign %, final loss, and final/peak Elo.

---

## Step 4 — Files to Copy Back to the Main Machine (`paper/logs/5060ti/`)

Once complete, copy these files from the RTX 5060 Ti machine into `paper/logs/5060ti/` on the main Mac workspace:

1. `paper/benchmark_results_<rtx_5060_ti_slug>.json`
2. `paper/benchmark_report_<rtx_5060_ti_slug>.md`
3. `curriculum_console.log` *(if used)*
4. All `logs_*.log` files from the repository root produced during the 3-stage curriculum run
