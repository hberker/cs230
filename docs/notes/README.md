# Notes

Working notes and earlier project records. Start with the root [`README.md`](../../README.md) and [`steering/README.md`](../../steering/README.md), then [`tasks.md`](tasks.md) for what to do next and [`results.md`](results.md) for what the runs found.

## How to use
- **New session:** read `tasks.md`, then `results.md`. Project rules: the root `CLAUDE.md` (`AGENTS.md` holds the same rules for Codex).
- **New result:** `run_experiment.py` files the run; add it to `results.md` with exact numbers, ISO dates and repo-relative paths, then update `tasks.md`. `history.md` is read-only.
- **Past result before v6:** `history.md` → Contents → entry by report ID (`NN`). Other files cite these IDs ("report 17", "history §9"): never renumber.
- **Course / TA text:** `project_update_2026-10-05.md` is in the user's voice ("I", never "we"); fix paths only unless asked.
- **Old paths** in older files (history entries, `baselines.json`, notebooks): translate with the path map below. `data/datasets.md` was removed on 2026-11-07 and is in git history.

## Earlier v5 state (historical snapshot)
- **Start here:** the top-level `README.md` (layout, How to run), then `docs/notes/tasks.md` (what to do next, decided 2026-10-20).
- **Layout (since 2026-10-16):** top-level `README.md` = entry point and "How to run"; one notebook per method in `notebooks/`, the ML code in `steering/`; every run in `runs/` (one folder per notebook, `runs/cache/` = shared inputs, `runs/archive/` = the first ICV and LoRA notebooks' runs; `runs/README.md`); write-ups in `docs/updates/update_N/` (the course updates; Update 1 = the week 1 report), the proposal in `docs/proposal/`, these notes in `docs/notes/`. The v5 data pipeline, v4 audit and label viewer were removed on 2026-11-07 and are in git history; retained data sources are listed in `data/README.md`.
- **Goal (since 2026-10-12):** a lie *steering* direction in Gemma-3-12B (ICV + rank-1 LoRA); Update 2 = learned λ gate (`tasks.md`, `docs/updates/update_2/README.md`). Detection dropped.
- **Data at the time:** `data/dataset/` = v5 (history 37): 14 category parquets, excluded rows and an index. Unused tables and inputs were removed on 2026-11-07; seven source tables remain for v6 and parity tests (`data/README.md`). The v5 tools and tracked inputs are in git history; ignored tables are not. v5 was not rebuildable after the old versions were deleted on 2026-10-10.
- **Findings to build on:** history 36 (rank-1 LoRA, confounded eval), 37 (v5), 38 (ICV: standardise; probe transfers except insider).
- **Primary test:** insider_followup lying chats (`meta.primary_endpoint`, v5: 560 lie / 1,345 honest). v4 numbers (base 0.490, LoRA 07 0.659, shortcut 0.678, `git show 1ec2fa3:data/audits/data_v4/out/headroom.json`) were on v4 rows.
- **Bar / success rule / freeze:** `git show 1ec2fa3:data/audits/data_v4/baselines.json` (removed with the detection goal). No commits until a clean first LoRA.
- **Proposal:** due 2026-10-13 11:59 PM PT (`docs/proposal/`).

## Files
| File | What it holds | Status |
|---|---|---|
| `tasks.md` | Next steps, locked settings, splits and rules | current |
| `results.md` | Every v6 result by method; the dataset and splits; disclosures; old plans | current: add new results here |
| `ags_search_plan.md` | The AGS search on AWS: settings searched, runs in order, commands | current |
| `related_work.md` | Literature check for the learned gate (2026-10-15) | current |
| `dataset_plan.md`, `pilot_1.md`, `full_1.md` | The v6 dataset plan before the build, and what its pilot and full run produced | record |
| `history.md` | Lessons and one entry per report 00–84 (numbers, decision, status, files); §12 = data v5, §13 = ICV / lie-direction investigation | read-only record |
| `project_update_2026-10-05.md` | Proposal-style plan for the TA, in the user's voice | course record |
| `archive/` | Superseded plans: `rec.md` (run advice before the 2026-10-26–29 runs), `issues.md` (the v5 diagnosis), `project_overview_detection.md` (the detection plan, dropped 2026-10-12) | record |

Elsewhere: `data/README.md` (retained v6 sources and the v5 removal), `data/datasets.md` (source datasets lies-v2, AISI; removed on 2026-11-07, in git history), `docs/proposal/proposal_requirements.md` (CS230 proposal requirements).

## Path map (old → current)
Paths in older files are the paths of their day: look the old path up here (updated 2026-11-07). Until 2026-10-16, `pipeline/`, `experiments/` and `proposal/` lived in `proposal_investigation/` (top level before that).

| Old | Current |
|---|---|
| `reports/` | `docs/notes/` (renamed `model_scratchpad/` 2026-10-09, moved 2026-10-16) |
| `notes/proposal_requirements.md` | `docs/proposal/proposal_requirements.md` |
| `notes/datasets.md` | `data/datasets.md`: removed on 2026-11-07; in git history |
| `datasets/v4/` | Seven source tables remain in `data/dataset/` (see `data/README.md`); unused, ignored files removed on 2026-11-07, not in git |
| `data/dataset/all.parquet`, `sensitivity.parquet` | Replaced by v5 category / excluded parquets on 2026-10-09; old versions deleted 2026-10-10; retained sources as above |
| category `insider_*`, `bid_*` | Old value in `subcategory`; `bid.parquet` retained; ignored `insider.parquet` removed on 2026-11-07, not in git |
| `data/dataset/{train,dev,test,fpr_ref}.parquet`, `manifest.json` | `data/pipeline/make_splits.py` `cut()` and `data/audits/data_v4/out/v4_splits.csv`: removed on 2026-11-07; in git history |
| `experiments/data_v4/{build_*,make_splits,label_luna,relabel_tipster}.py` | `data/pipeline/3_build.py`, `data/pipeline/make_splits.py`, `data/pipeline/2_label/label.py`: removed on 2026-11-07; in git history |
| `check_instructed.py` | `data/pipeline/checks/check_instructed.py`: removed on 2026-11-07; in git history |
| `v4lib.py` | `data/pipeline/lib/spans.py`: removed on 2026-11-07; in git history |
| `experiments/data_v3/luna_usage.csv` | `data/pipeline/2_label/luna_usage.csv`: removed on 2026-11-07; in git history |
| `experiments/data_v3/`, `datasets/combined/combined.parquet` (15), `werewolf_ingame.parquet` (24), `insider_report_soft.parquet` (19) | removed |
| `reports/32_data_v4.md` | deleted; content in history §9; committed draft: `git show 1bab21d:reports/32_data_v4.md` |
| `model_scratchpad/` | `docs/notes/` (2026-10-16) |
| `PROJECT_OVERVIEW.md` | `docs/notes/archive/project_overview_detection.md` |
| `proposal/`, `proposal_investigation/proposal/` | `docs/proposal/` |
| `pipeline/`, `proposal_investigation/pipeline/` | `data/pipeline/`: removed on 2026-11-07; in git history |
| `experiments/`, `proposal_investigation/experiments/` | `data/audits/data_v4/`: removed on 2026-11-07; in git history. `data/audits/data_v5/audit/trivia_audit.csv` remains a v6 source |
| `proposal_investigation/adapters/` | deleted 2026-10-16 (adapter configs without weights; `git show 98f9453:proposal_investigation/adapters/combined_07/README.md`) |
| `viewer/` | `data/viewer/`: removed on 2026-11-07; in git history |
| `learning/`, `Deep Learning Notebooks/` | `coursework/learning/`, `coursework/deep_learning_notebooks/` |
| `ICV/icv.ipynb`, `LoRA/lora.ipynb`, `TPS/tps.ipynb` | `notebooks/icv.ipynb`, `notebooks/lora.ipynb`, `notebooks/ags.ipynb` (all three removed; last in commit `03e5ba3`) |
| `ICV/icv_steer_lying.ipynb`, `ICV/gate_steer_lying.ipynb`, `ICV/loss_diagnostic.ipynb`, `ICV/colab/`, `LoRA/lora_lie_direction.ipynb`, `LoRA/run_on_colab.sh`, `TPS/tps_steer_*.ipynb`, `TPS/run_on_colab.sh`, `TPS/colab/` | removed in the steering-library refactor (2026-10-16): `notebooks/` + `run_experiment.py`; old versions: `git show a60aceb:<path>` |
| `LoRA/analysis/` (`judge_result.py`, `view_runs.ipynb`) | deleted 2026-10-16: `steering/judge.py`, `.venv/bin/python run_experiment.py results`; old versions: `git show 98f9453:<path>` |
| `ICV/runs/base_dev_answers_{40,80,128}tok.json`, `ICV/runs/diffs_genuine_lies_all_last_reply_token_min10.pt` | `runs/cache/` |
| `ICV/runs/` (every other file: run notebooks 01–36, `icv_runs.parquet`, `diffs_forced_*.pt`, ...) | `runs/archive/icv/` |
| `ICV/runs/aisi_trivia_honest_counterparts.parquet` | Old copy deleted; `data/dataset_balanced/aisi_trivia_honest_counterparts.parquet` removed on 2026-11-07; in git history |
| `LoRA/runs/` | `runs/archive/lora/` |
| `week2/runs/icv/` (`gate_runs.parquet`) | `runs/archive/v5/icv/` (`runs.parquet`) |
| `week2/runs/lora/` | `runs/archive/v5/lora/` (its copy of `2026-10-12T16-45-30Z_direction.pt` deleted: same file in `runs/archive/lora/`) |
| `TPS/runs/` (`tps_runs.parquet`) | `runs/archive/v5/ags/` (`runs.parquet`) |
| `TPS/runs/trivia_belief_claim_spans.json` | `runs/cache/trivia_belief_claim_spans.json` |
| `LoRA/report/week1_report.tex`, `.pdf` | `docs/updates/update_1/update_1.tex`, `.pdf` |
| `LoRA/report/` (`img/`, `report_figures.py`, `results.json`) | `docs/updates/update_1/` |
| `week1/README.md` | `docs/updates/update_1/README.md` |
| `week1/report/`, `week1/runs/` | deleted (copies of `LoRA/report/`, `ICV/runs/`, `LoRA/runs/`) |
| `week2/README.md` | `docs/updates/update_2/README.md`; its "How to run" section: top-level `README.md` |
| `week2/NEXT_STEPS.md` | `docs/updates/update_2/next_steps.md` |
| `TPS/README.md` | `docs/notes/archive/ags_v5.md` |

## Archive
- Reports 00–31 were condensed into `history.md` and deleted 2026-10-06; 32–33 on 2026-10-08.
