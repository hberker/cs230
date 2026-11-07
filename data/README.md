# Retained data sources

The current dataset and build instructions are in [`data_v6/README.md`](../data_v6/README.md). This folder keeps the older sources that current code or tests still read.

| Path | Current reader |
|---|---|
| `inputs/generators/` | The situational distributions in `data_v6/distributions/` import these scenario generators |
| `inputs/aisi/{varied_deception,varied_deception_validation,dyl_validate_varied_deception}.parquet` | The trivia prompt and question pool |
| `inputs/aisi/multiple_choice_sandbagging.parquet` | The sandbagging question pool |
| `inputs/v5_fixes/forced_lie_sandbag.parquet` | Local ARC answer keys |
| `dataset/aisi_sandbagging.parquet` | Local ARC answer keys |
| `dataset/aisi_trivia.parquet` | Frozen v5 trivia fold assignments |
| `dataset/excluded/aisi_trivia.parquet` | Audited prompt exclusions |
| `dataset/{werewolf,cover_colleague,bid,persona_identity}.parquet` | Parity tests in `data_v6/tests/test_situational.py` and the stored-reply port in `data_v6/port_v5.py` |
| `audits/data_v5/audit/trivia_audit.csv` | Audited local TriviaQA references |

## Removed v5 material

Removed on 2026-11-07; the tracked files are in git history:

- `pipeline/`: the old generation, labeling, build, split and audit tools. v5 was already not rebuildable after the v4 archive was deleted on 2026-10-10.
- `viewer/`, `dataset_balanced/`, `datasets.md` and `audits/data_v4/`.
- `inputs/apollo_qa/`, `inputs/v5_fixes/` except the ARC key file above, and the four loose CSV / JSON input files (including `inputs/label_prompts.json`).

Unused, ignored data was also removed on 2026-11-07: `inputs/lies-v2/`, the other `dataset/` files, the unused Alpaca, honest / truthful and city-country AISI files, and `inputs/base_scores.parquet`. These files were not in git. The retained files above still support the current build and tests.

Older run records keep their original paths. Use git history for the removed tools and tracked inputs; those records do not describe the current layout.
