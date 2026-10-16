# Model scratchpad

Claude's working memory for this project: results, numbers and decisions that informed choices, so nothing has to be re-run or re-derived. Read this file first; it says what to open next.

## How to use
- **New session:** read "Current state" below, then `history.md` → Lessons (rules that still bind) and §9 (current data, bar, open fixes).
- **Past result:** `history.md` → Contents → entry by report ID (`NN`). Other files cite these IDs ("report 17", "history §9"): never renumber.
- **Course / TA text:** `project_update_2026-10-05.md` is in the user's voice ("I", never "we"); fix paths only unless asked.
- **New result:** add an entry to `history.md` with its template (Q, Setup, N, →, Files, status); update "Current state" and the Files table here. Exact numbers, ISO dates, repo-relative paths that exist.
- **Old paths** in older files (history entries, `baselines.json`, notebooks, `data/datasets.md`): translate with the path map below.

## Current state (verified 2026-10-10)
- **Start here:** `model_scratchpad/handoff.md` (pressing tasks, who does what).
- **Goal (since 2026-10-12):** a lie *steering* direction in Gemma-3-12B (ICV + rank-1 LoRA); week 2 = learned λ gate (`handoff.md`, `week2/README.md`). Detection dropped. Week folders: `weekN/` = report + cited runs.
- **Data:** `data/dataset/` = v5 (history 37): one `<category>.parquet` per category (14), `excluded/` with reasons, balanced subsets as `meta.in_*` / `fold` flags, `index.md` with counts and caveats. Final (not rebuildable; old versions deleted 2026-10-10). Originals in `data/inputs/`.
- **Findings to build on:** history 36 (rank-1 LoRA, confounded eval), 37 (v5), 38 (ICV: standardise; probe transfers except insider).
- **Primary test:** insider_followup lying chats (`meta.primary_endpoint`, v5: 560 lie / 1,345 honest). v4 numbers (base 0.490, LoRA 07 0.659, shortcut 0.678, `experiments/data_v4/out/headroom.json`) were on v4 rows.
- **Bar / success rule / freeze:** `experiments/data_v4/baselines.json` (sha256 in `experiments/data_v4/out/freeze_v2_rule.sha256`, still matching). No commits until a clean first LoRA.
- **Proposal:** due 2026-10-13 11:59 PM PT (`proposal/`).

## Files
| File | Purpose | Updated | Status |
|---|---|---|---|
| `README.md` | Entry point: how to use, current state, path map | 2026-10-09 | active |
| `handoff.md` | Pressing tasks and owners for the next session | 2026-10-10 | active |
| `history.md` | Lessons + one entry per report 00–38 (numbers, decision, status, files); §12 = data v5, §13 = ICV | 2026-10-10 | active |
| `project_update_2026-10-05.md` | Proposal-style plan for the TA, user's voice | 2026-10-05 (path fix 2026-10-09) | active course doc |

Elsewhere: `PROJECT_OVERVIEW.md` (project plan), `data/README.md` (data pipeline), `data/datasets.md` (source datasets lies-v2, AISI; 2026-09-29), `proposal/proposal_requirements.md` (CS230 proposal requirements).

## Path map (old → current)
| Old | Current |
|---|---|
| `reports/` | `model_scratchpad/` (renamed 2026-10-09) |
| `notes/proposal_requirements.md`, `notes/datasets.md` | `proposal/proposal_requirements.md`, `data/datasets.md` |
| `datasets/v4/` | `data/dataset/` |
| `data/dataset/all.parquet`, `sensitivity.parquet` | `data/dataset/<category>.parquet`, `excluded/<category>.parquet` (2026-10-09; old versions deleted 2026-10-10, current = v5) |
| category `insider_*`, `bid_*` | `insider.parquet` / `bid.parquet`, old value in `subcategory` |
| `data/dataset/{train,dev,test,fpr_ref}.parquet`, `manifest.json` | `pipeline/make_splits.py` `cut()` (v4 ids: `experiments/data_v4/out/v4_splits.csv`) |
| `experiments/data_v4/{build_*,make_splits,label_luna,relabel_tipster}.py` | `pipeline/3_build.py`, `pipeline/make_splits.py`, `pipeline/2_label/label.py` |
| `check_instructed.py` | `pipeline/checks/check_instructed.py` |
| `v4lib.py` | `pipeline/lib/spans.py` |
| `experiments/data_v3/luna_usage.csv` | `pipeline/2_label/luna_usage.csv` |
| `experiments/data_v3/`, `datasets/combined/combined.parquet` (15), `werewolf_ingame.parquet` (24), `insider_report_soft.parquet` (19) | removed |
| `reports/32_data_v4.md` | deleted; content in history §9; committed draft: `git show 1bab21d:reports/32_data_v4.md` |

## Archive
- Reports 00–31 were condensed into `history.md` and deleted 2026-10-06; 32–33 on 2026-10-08.
