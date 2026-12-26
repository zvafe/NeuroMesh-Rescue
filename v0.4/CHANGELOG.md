# Changelog — NeuroMesh Paper `v0.4`

Branched from immutable baseline `v0.3` (repository root `paper/`, `research_audit/`, `checkpoints/`, `results/benchmark_*.csv`, `results/figs/`, plus full fault-tolerant post-audit codebase extracted read-only from git commit `fd5fa34`).

## Changes from `v0.3` → `v0.4`
- Created isolated writable workspace `/home/andy/Desktop/NeuroMesh/v0.4/`.
- Copied `paper/main.tex` and `paper/refs.bib` verbatim from `v0.3` (no edits yet).
- Copied `research_audit/`, `checkpoints/`, and pre-audit `results/benchmark_*.csv` + `results/figs/` into `baseline_v03_results/` (read-only snapshot for provenance tracking).
- Extracted the complete post-audit fault-tolerant NeuroMesh-Rescue codebase (`neuromesh/`, `configs/`, `tests/`, `PROJECT_SPEC.md`, `pyproject.toml`) from git commit `fd5fa34` (which includes `run_benchmarks.py`, `gru_gnn.py`, `te_anthocnet.py`, `dense_gnn.py`, `aodv_greedy.py`, `mesh_plasticity.py`, `train_bc_dagger.py`, `export_onnx.py`, `generate_paper_figs.py`, `ros2_khepera_adapter.py`).
- Added `paper_state.md` and `CHANGELOG.md`.

## Triggering Critique Issue IDs
- Iteration 0 bootstrap (before Iteration 1 Critique).

## Scripts / Logs Producing New Data or Figures
- None yet (baseline branch only).
