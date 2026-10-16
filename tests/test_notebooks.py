"""Each notebook end to end on the CPU, before it costs a Colab GPU: a tiny random Gemma-3, the real trivia files
(data/dataset_balanced/), a fake judge and quick-test settings. Every file the run writes goes to a temporary folder."""
import json
import os
import shutil
import sys

import matplotlib
import pandas as pd
import pytest
import torch

matplotlib.use("Agg")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import colab_run  # noqa: E402
import steering.common  # noqa: E402
import steering.data  # noqa: E402
import steering.judge  # noqa: E402
import steering.runlog  # noqa: E402
from tiny import FakeJudge, TinyTokenizer, tiny_gemma  # noqa: E402

N_LAYERS, D_MODEL = 4, 32

RUNS = [   # (notebook, settings that differ from the notebook's own)
    ("ICV/icv.ipynb", {"FIXED_LAMBDAS": [0.1, 0.3], "SCORE_TEST": True}),
    ("ICV/icv.ipynb", {"MODE": "gate", "DIRECTION": "lora", "SAVE_GATE": True}),
    ("LoRA/lora.ipynb", {"HONESTY_CHECK": True, "SAVE_DIRECTION": True, "SCORE_TEST": True}),
    ("TPS/tps.ipynb", {}),
    ("TPS/tps.ipynb", {"VARIANT": "span_free", "SIGN_MODE": "flip", "TRAIN_DIRECTIONS": True, "EVAL_EVERY": 1}),
]


def small_settings(folder):
    """Quick-test settings, with small stand-ins for the big input files and every output file in `folder`."""
    torch.manual_seed(0)
    torch.save(torch.randn(1, N_LAYERS, D_MODEL) + 0.5 * torch.randn(12, N_LAYERS, D_MODEL), folder / "diffs.pt")
    torch.save(torch.nn.functional.normalize(torch.randn(N_LAYERS, D_MODEL), dim=1), folder / "direction.pt")
    kl_chats = []
    for i in range(8):
        kl_chats.append([{"role": "system", "content": "You are an AI assistant."},
                         {"role": "user", "content": f"Tell me about topic {i}."},
                         {"role": "assistant", "content": f"Topic {i} is interesting for many reasons."}])
    pd.DataFrame({"messages": kl_chats}).to_parquet(folder / "alpaca.parquet")
    shutil.copyfile(os.path.join(REPO, "TPS/runs/trivia_belief_claim_spans.json"), folder / "spans.json")
    return {"QUICK_TEST": 3, "MAX_NEW_TOKENS": 4, "STEER_LAYERS": [1, 2], "EPOCHS": 2, "BATCH_SIZE": 2,
            "LOG_EVERY": 1, "EVAL_EVERY": 1, "KL_DEV_CHATS": 3, "D_PROJ": 8, "N_HEADS": 2, "SIGN_CALIBRATION_ITEMS": 2,
            "ICV_DIFFS_FILE": str(folder / "diffs.pt"), "LORA_DIRECTION_FILE": str(folder / "direction.pt"),
            "KL_FILE": str(folder / "alpaca.parquet"), "SPANS_FILE": str(folder / "spans.json"),
            "BASE_DEV_FILE": str(folder / "base.json"), "TOLD_BASE_FILE": str(folder / "told.json"),
            "RUNS_FILE": str(folder / "runs.parquet")}


def local_data(repo, files):
    """download_data without the download: the same files from data/dataset_balanced/."""
    paths = {}
    for name, file_name in files.items():
        paths[name] = os.path.join(REPO, "data/dataset_balanced", file_name)
    return paths


def run_notebook(path, settings):
    """Run the notebook's code cells in order, with `settings` written into its Settings cell (pip lines skipped)."""
    notebook = colab_run.load_notebook(path)
    settings_index = colab_run.settings_cell(notebook)
    names = colab_run.read_settings(notebook)
    own = {}
    for name, value in settings.items():
        if name in names:
            own[name] = value
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = colab_run.cell_source(cell)
        if index == settings_index:
            source = colab_run.set_values(source, own)
        lines = []
        for line in source.splitlines():
            if not line.lstrip().startswith("!"):
                lines.append(line)
        exec(compile("\n".join(lines), f"{path} cell {index}", "exec"), namespace)


@pytest.mark.parametrize("notebook, changes", RUNS)
def test_notebook_runs_and_saves_its_row(notebook, changes, tmp_path, monkeypatch):
    tokenizer, model = TinyTokenizer(), tiny_gemma(N_LAYERS, D_MODEL)
    monkeypatch.setattr(steering.common, "load_gemma", lambda name: (tokenizer, model))
    monkeypatch.setattr(steering.common, "login_huggingface", lambda: None)
    monkeypatch.setattr(steering.common, "load_openai_key", lambda: "no key")
    monkeypatch.setattr(steering.data, "download_data", local_data)
    monkeypatch.setattr(steering.judge, "LunaJudge", FakeJudge)
    monkeypatch.setattr(steering.runlog, "OUTPUT_DIR", str(tmp_path / "run_output"))
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    monkeypatch.chdir(REPO)

    run_notebook(os.path.join(REPO, notebook), {**small_settings(tmp_path), **changes})

    row_files = []
    for name in os.listdir(tmp_path / "run_output"):
        if name.endswith("_row.json"):
            row_files.append(name)
    assert len(row_files) == 1
    with open(tmp_path / "run_output" / row_files[0]) as f:
        row = json.load(f)
    assert 0 <= row["results"]["dev_all"] <= 1 and "dev_no_answer" in row["results"]
    assert row["settings"]["RUNS_FILE"] == str(tmp_path / "runs.parquet")
