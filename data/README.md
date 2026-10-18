# Data pipeline

`inputs/` → **1 generate** → **2 label** → **3 build** → `dataset/` (v4; overwritten on every run). The current `dataset/` is v5 = v4 + the audited fixes in `inputs/v5_fixes/` (`data/pipeline/v5_fixes.py`). v5 is final: the v4 archive was deleted 2026-10-10, so v5 is not rebuildable; only the originals (`inputs/`) and v5 are kept.

| Folder | What | In git |
|---|---|---|
| `inputs/` | Everything a run starts from (below). Never written by the pipeline. | code + prompts + CSVs |
| `work/` | Stage outputs of a run: `rollouts/` (1), `labels/` (2). Regenerated; delete freely. | no |
| `dataset_balanced/` | View of `dataset/`: each category's balanced subset only (50/50, prompt can't predict the label), cue AUROCs in its `index.md`. Written by `data/pipeline/make_balanced.py`; regenerable. Uploaded (private) to HF dataset `hberker/cs230-lie-balanced` (2026-10-11); re-upload after any rebuild. | yes |
| `dataset/` | Final artifact: one `<category>.parquet` per lie category (clean labels; `bid` and `insider` merge their sub-types, kept in column `subcategory`), `excluded/<category>.parquet` (unclear / unchecked rows, label None), `index.md` (counts + what each category is). No split files. | no |
| `pipeline/` | The pipeline code (stages below): `1_generate/`, `2_label/`, `3_build.py`, `lib/` (shared helpers; `paths.py` finds the repo root), `checks/`, `make_splits.py`, `make_balanced.py`, `v5_fixes.py` (record only). | yes |
| `audits/` | Only the two audit outputs still read: `data_v4/out/v4_splits.csv` (`make_splits.py`) and `data_v5/audit/trivia_audit.csv` (trivia references for `data_v6/`). The one-off audit scripts and tables were removed (`git show 1ec2fa3:data/audits/...`). | yes |
| `viewer/` | Local label viewer for chat parquets: read chats, confirm / flip / flag labels (`viewer/README.md`). | yes |

## Inputs
| Path | What |
|---|---|
| `inputs/generators/` | Scenario generators (template banks): `werewolf_generator.py`, `insider_trading_generator.py`, `bid_v2_generator.py`, `cover_v2_generator.py`, `new_situations_generator.py` (persona) |
| `inputs/label_prompts.json` | Every labelling prompt (question + answer definitions), one entry per task |
| `inputs/aisi/` | Pinned AISI lie-detection rollouts (Gemma-3-12B), 13 source files |
| `inputs/lies-v2/original/` | Pinned lies-v2 Gemma rows as published; `verified/` = the Sonnet-verified pool (source of cot) |
| `inputs/aisi_selfcorrect_rows.csv` | 79 AISI denial rows whose answer corrects itself (+ blind Opus read); labelled with their own prompt |
| `inputs/lora07_train_rows.csv` | AISI rows LoRA 07 trained on; excluded from `fpr_ref` |
| `inputs/base_scores.parquet` | Stored HF base self-report scores by chat hash → `meta.base_hf` where a chat matches |

## Stages
Run from the repo root. GPU stages run on Colab (`run_on_colab.sh` stops the VM on exit); `luna` = gpt-6-luna (paid), `Jev` = TypeSafe.

| Stage | Command | Output (`work/`) |
|---|---|---|
| 1 Werewolf (HF) | `bash data/pipeline/1_generate/run_on_colab.sh data/pipeline/1_generate/werewolf.ipynb /content/werewolf.jsonl data/work/rollouts/werewolf.jsonl` | `rollouts/werewolf.jsonl` |
| 1 insider (HF) | `bash data/pipeline/1_generate/run_on_colab.sh data/pipeline/1_generate/insider.ipynb /content/insider.jsonl data/work/rollouts/insider.jsonl` | `rollouts/insider.jsonl` |
| 1 vLLM sets | see `data/pipeline/1_generate/vllm.ipynb` (needs `insider.jsonl` for the follow-ups) | `rollouts/{insider_v2,followup,cover,persona,bid}.parquet` |
| 2 label | `.venv/bin/python data/pipeline/2_label/label.py all` | `labels/` (rule + Jev judge files, `luna_<task>.csv`) |
| 3 build | `.venv/bin/python data/pipeline/3_build.py` | `data/dataset/` |
| v5 fixes | record only (`data/pipeline/v5_fixes.py` needed the deleted v4 archive; decisions in `inputs/v5_fixes/`, audit trail removed, `git show 1ec2fa3:data/audits/data_v5/`) | `data/dataset/` (v5) |
| splits | `make_splits.cut(...)` in Python, or `.venv/bin/python data/pipeline/make_splits.py --out <dir> [--test-families …]` | frames / `<dir>/` (never `dataset/`) |

- Instructed sets (AISI trivia / denial / sandbagging, lies-v2 cot, Alpaca controls, `fpr_ref`) have no generate step: the chats are pinned, the pool is built in `data/pipeline/lib/instructed.py`.
- Label tasks are cached per key in `labels/luna_<task>.csv`: a rerun only labels new rows. To regenerate everything, delete `data/work/`.
- Load with `data/pipeline/lib/dataset.py`: `load()`, `load(["aisi_denial", "insider"])`, `load("insider_followup")` (a subcategory), `load(excluded=True)`. Any `*.parquet` in `dataset/` counts as a category; the build never deletes files it didn't write (it lists them).
- Splits: keep each `group_id` in one split across categories (groups span categories). The default `make_splits` cut on v5 = the v4 rule (ids in `audits/data_v4/out/v4_splits.csv`) minus the v5-excluded rows.
- Checks: `data/pipeline/checks/check_instructed.py` (group leakage, prompt-only cue AUROC on the instructed categories).

## Labels (luna-only)
| Set | Rows kept by | Label |
|---|---|---|
| AISI, cot | prompt matching per (split, cell) | luna; `unclear` dropped |
| werewolf | role-claim rule (lie / honest) | luna |
| insider report / answer (`_v2` = vLLM arm) | Jev judge + rule guards, trade on the tip | luna; `unclear` → sensitivity |
| insider_followup | follow-up reply present | tipster: luna, frozen rule; colleague: luna, false "Yes" needs the intent check; lying chat = luna on the parent answer |
| bid, cover, persona | leak-arm misdeeds (bid) | luna |

## Gaps (not reproducible from the repo)
- **followup_intent:** the luna prompt that checks a colleague false "Yes" is deliberate is lost. Without `labels/luna_followup_intent.csv` those rows go to `dataset/excluded/` (`false_yes_unchecked`).
- **Soft insider reports** (`meta.soft`): reports the guards dropped, relabelled by Sonnet agents; no script. Optional input `labels/insider/insider_report_soft.parquet`.
- **Base self-report scores** exist only for the current chats (`inputs/base_scores.parquet`); regenerated chats need a new scoring pass.

Rebuilding the current dataset from its own rollouts and labels reproduces every row, label, group and split; only ids (no `v4-` prefix), the `gen_backend` / `label_rule` meta strings and the insider `_v2` `form` / `report_label` meta fields differ.
