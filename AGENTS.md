# AGENTS.md

Read `README.md` (project, folders, how to run) and `steering/README.md` (the code, file by file) first. Read `docs/notes/tasks.md` for what to do next and `docs/notes/results.md` for what the runs found.

## Checks
- `.venv/bin/python -m pytest tests/ data/tests/` (CPU: every notebook end to end on a tiny model, and the dataset code) and `.venv/bin/python -m pyflakes run_experiment.py steering tests data`, before every commit and before any Colab or AWS run.

## Rules
- **Records are read-only:** never edit `runs/**` parquets, executed notebooks, `.pt` files or logs, `docs/notes/history.md`, or the Update 1 report (`docs/updates/update_1/`). Moving is fine; new runs are added only by `run_experiment.py`.
- **Keys:** never print, log or commit them (`api_keys/`, `HF_TOKEN`, `OPENAI_API_KEY`, `COLAB_TOKEN_JSON`); never ask for them in chat.
- **Decisions:** ask before deciding any experiment, its settings, a launch, or a stop outside an agreed stop rule; discuss it with an honest recommendation, and launch Colab or AWS runs only on an explicit go. Fixes and cleanup need no ask.
- **GPU:** a `QUICK_TEST=3` run before the first full run of a new or changed notebook (skip it for settings changes on a notebook that has already run).
- **Readability first:** this is a class report and the reader is not an ML expert. Plain names, short docstrings that say what and why, no unused options.
- **Settings:** hyperparameters live in each notebook's Settings cell (override with `--set`); the library keeps defaults.
- **Merging:** merge commits, not squash: docs cite commit hashes (`a60aceb`, `ffaf787`).
