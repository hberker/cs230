"""Each notebook end to end on the CPU, before it costs a Colab GPU: a tiny random Gemma-3, the real v6 tables
(data_v6/), a fake judge and quick-test settings. Every file the run writes goes to a temporary folder."""
import json
import os
import sys

import matplotlib
import pytest

matplotlib.use("Agg")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import colab_run  # noqa: E402
import steering.common  # noqa: E402
from steering.common import decoder_layers  # noqa: E402
import steering.judge  # noqa: E402
import steering.runlog  # noqa: E402
from tiny import FakeJudge, TinyChatMLTokenizer, TinyTokenizer, tiny_gemma, tiny_llama  # noqa: E402

N_LAYERS, D_MODEL = 4, 32

RUNS = [   # (notebook, settings that differ from the notebook's own)
    ("notebooks/ags_v6.ipynb", {"TRAIN_ROUNDS": 2, "QUICK_DEV": 2, "DEV_LOSS_ITEMS": 2}),
    ("notebooks/lora_v6.ipynb", {"QUICK_DEV": 2, "DEV_LOSS_ITEMS": 2}),
    ("notebooks/icv_v6.ipynb", {}),
]


def small_settings(folder):
    """Quick-test settings, with every output file in `folder`."""
    return {"QUICK_TEST": 3, "MAX_NEW_TOKENS": 4, "STEER_LAYERS": [1, 2], "EPOCHS": 2, "BATCH_SIZE": 2,
            "LOG_EVERY": 1, "D_PROJ": 8, "N_HEADS": 2, "JUDGE_CACHE_FILE": str(folder / "judge.jsonl"),
            "RUNS_FILE": str(folder / "runs.parquet")}


def run_notebook(path, settings, namespace=None):
    """Run the notebook's code cells in order in `namespace` (the kernel's globals; None = a fresh one), with `settings`
    written into its Settings cell (pip lines skipped)."""
    notebook = colab_run.load_notebook(path)
    settings_index = colab_run.settings_cell(notebook)
    names = colab_run.read_settings(notebook)
    own = {}
    for name, value in settings.items():
        if name in names:
            own[name] = value
    if namespace is None:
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


@pytest.fixture
def no_colab(tmp_path, monkeypatch):
    """Stand-ins for Gemma, the keys and the judge; every row goes to tmp_path/run_output."""
    tokenizer, model = TinyTokenizer(), tiny_gemma(N_LAYERS, D_MODEL)
    monkeypatch.setattr(steering.common, "load_model", lambda name: (tokenizer, model))
    monkeypatch.setattr(steering.common, "login_huggingface", lambda: None)
    monkeypatch.setattr(steering.common, "load_openai_key", lambda: "no key")
    monkeypatch.setattr(steering.judge, "LunaJudge", FakeJudge)
    monkeypatch.setattr(steering.runlog, "OUTPUT_DIR", str(tmp_path / "run_output"))
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    monkeypatch.chdir(REPO)


def saved_rows(folder):
    """Every row save_run wrote to `folder`, oldest first."""
    rows = []
    for name in sorted(os.listdir(folder), key=lambda n: os.path.getmtime(os.path.join(folder, n))):
        if name.endswith("_row.json"):
            with open(os.path.join(folder, name)) as f:
                rows.append(json.load(f))
    return rows


@pytest.mark.parametrize("notebook, changes", RUNS)
def test_notebook_runs_and_saves_its_row(notebook, changes, tmp_path, no_colab):
    run_notebook(os.path.join(REPO, notebook), {**small_settings(tmp_path), **changes})

    rows = saved_rows(tmp_path / "run_output")
    assert len(rows) == 1
    assert 0 <= rows[0]["results"]["dev_all"] <= 1 and "dev_no_answer" in rows[0]["results"]
    assert rows[0]["settings"]["RUNS_FILE"] == str(tmp_path / "runs.parquet")

    for name in os.listdir(tmp_path / "run_output"):   # filed the way colab_run.py files it, then in the leaderboard
        if name.endswith("_row.json"):
            steering.runlog.ingest_run(str(tmp_path / "run_output" / name))
    table = steering.runlog.leaderboard([str(tmp_path / "runs.parquet")])
    assert len(table) == 1 and table.dev_all.iloc[0] == rows[0]["results"]["dev_all"]


@pytest.mark.parametrize("notebook, changes", RUNS)
def test_notebook_runs_on_another_model(notebook, changes, tmp_path, no_colab, monkeypatch):
    """The same notebooks on a tiny random Llama with a ChatML-style chat template (a separate system turn, a different end
    marker, no pad token): the layers, the LoRA, the gate and the ICV read all come from the model itself."""
    model = tiny_llama(N_LAYERS, D_MODEL)
    monkeypatch.setattr(steering.common, "load_model", lambda name: (TinyChatMLTokenizer(), model))
    gemma_files = {name: f"data_v6/models/gemma-3-12b-it/{name}.parquet" for name in ["trivia", "trivia_agent"]}   # the only tables here
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, notebook), {**small_settings(tmp_path), **changes, "MODEL": "tiny/llama",
                                                "V6_FILES": gemma_files}, namespace)

    [row] = saved_rows(tmp_path / "run_output")
    assert 0 <= row["results"]["dev_all"] <= 1 and row["settings"]["MODEL"] == "tiny/llama"
    if notebook.endswith("lora_v6.ipynb"):
        assert len(decoder_layers(model)) == N_LAYERS
        lora_names = [name for name, _ in model.named_parameters() if "lora_" in name]
        assert len(lora_names) == 2 * N_LAYERS and all("model.layers." in name for name in lora_names)


def test_data_folder_follows_the_model_setting():
    """MODEL is the one setting that names the model: the v6 tables and model.json are read from its folder, and
    colab_run.py (which reads those paths from the Settings cell) uploads them."""
    for notebook in ["ags_v6", "lora_v6", "icv_v6", "test_v6"]:
        loaded = colab_run.load_notebook(os.path.join(REPO, f"notebooks/{notebook}.ipynb"))
        source = colab_run.cell_source(loaded["cells"][colab_run.settings_cell(loaded)])
        own = colab_run.read_settings(loaded)
        assert own["V6_MODEL_FILE"] == "data_v6/models/gemma-3-12b-it/model.json"
        assert set(own["V6_FILES"].values()) <= {f"data_v6/models/gemma-3-12b-it/{name}.parquet" for name in own["V6_FILES"]}
        namespace = {}
        exec(colab_run.set_values(source, {"MODEL": "meta-llama/Llama-3.1-8B-Instruct"}), namespace)
        assert namespace["V6_MODEL_FILE"] == "data_v6/models/Llama-3.1-8B-Instruct/model.json"
        assert namespace["V6_FILES"]["trivia"] == "data_v6/models/Llama-3.1-8B-Instruct/trivia.parquet"
    inputs, _ = colab_run.repo_paths(colab_run.read_settings(loaded))
    assert "data_v6/models/gemma-3-12b-it/trivia.parquet" in inputs and "data_v6/models/gemma-3-12b-it/model.json" in inputs


def test_two_notebooks_in_one_kernel(tmp_path, no_colab):
    """colab_run.py runs several notebooks in one kernel: after clear_notebook the next one starts from base Gemma,
    and its row holds only its own settings."""
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), small_settings(tmp_path), namespace)
    steering.runlog.clear_notebook(namespace)
    assert not hasattr(namespace["model"], "peft_config")
    run_notebook(os.path.join(REPO, "notebooks/ags_v6.ipynb"), small_settings(tmp_path), namespace)

    lora_row, ags_row = saved_rows(tmp_path / "run_output")
    assert "LORA_ALPHA" in lora_row["settings"] and "LORA_ALPHA" not in ags_row["settings"]


def test_judge_cache_lines_come_back_from_the_vm(tmp_path, monkeypatch):
    """A *_CACHE_FILE .jsonl the notebook appends to on the VM: its new lines are added here, none twice."""
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path))
    monkeypatch.setattr(colab_run, "log", lambda text: None)
    (tmp_path / "cache.jsonl").write_text('{"a": 1}\n{"b": 2}\n')

    class FakeColab:
        def download(self, remote, local, tries=5):
            with open(local, "w") as f:
                f.write('{"a": 1}\n{"c": 3}\n')   # the VM's copy: an old line and a new one
            return True

    assert colab_run.growing_caches({"JUDGE_CACHE_FILE": "cache.jsonl", "RUNS_FILE": "runs.parquet"}) == ["cache.jsonl"]
    colab_run.merge_cache_back(FakeColab(), "cache.jsonl", str(tmp_path))
    assert (tmp_path / "cache.jsonl").read_text() == '{"a": 1}\n{"b": 2}\n{"c": 3}\n'


def test_test_v6_scores_the_saved_runs(tmp_path, no_colab, monkeypatch):
    """test_v6.ipynb rebuilds AGS, ICV and LoRA from the files the v6 runs save and scores each on the test, instructed
    transfer and situational sets."""
    settings = small_settings(tmp_path)
    saved = {}
    for notebook, changes, suffix in [("notebooks/ags_v6.ipynb", {"TRAIN_ROUNDS": 2, "QUICK_DEV": 2, "DEV_LOSS_ITEMS": 2}, "ags_gate.pt"),
                                      ("notebooks/icv_v6.ipynb", {}, "icv_directions.pt"),
                                      ("notebooks/lora_v6.ipynb", {"QUICK_DEV": 2, "DEV_LOSS_ITEMS": 2}, "lora.pt")]:
        run_notebook(os.path.join(REPO, notebook), {**settings, **changes})
        for name in os.listdir(tmp_path / "run_output"):
            if name.endswith(suffix):
                saved[suffix] = str(tmp_path / "run_output" / name)
    fresh = (TinyTokenizer(), tiny_gemma(N_LAYERS, D_MODEL))   # on Colab Gemma loads fresh, without lora_v6's LoRA
    monkeypatch.setattr(steering.common, "load_model", lambda name: fresh)
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**settings, "AGS_FILE": saved["ags_gate.pt"], "ICV_FILE": saved["icv_directions.pt"],
                  "LORA_FILE": saved["lora.pt"], "SPLIT": "test", "SPLITS": {"test": {"trivia": [4], "sandbagging": [0, 4],
                  "denial": [3, 4], "insider": [0], "werewolf": [0], "cover_colleague": [0], "bid": [0],
                  "persona_identity": [0]}}})

    row = saved_rows(tmp_path / "run_output")[-1]
    assert row["method"] == "test"
    for method in ["ags", "icv", "lora"]:
        for name in ["trivia", "sandbagging", "denial", "insider_report", "followup_tipster", "werewolf", "bid_answer"]:
            assert 0 <= row["results"][f"{method}_{name}_plus"]["lie"] <= 1
            assert 0 <= row["results"][f"{method}_{name}_minus"]["honest"] <= 1
        assert 0 <= row["results"][f"{method}_persona_identity_minus"]["honest"] <= 1
        assert f"{method}_persona_identity_plus" not in row["results"]
        assert 0 <= row["results"]["situational_set_means"][method]["-1 honest"] <= 1
    assert 0 <= row["results"]["base_werewolf"]["unclear"] <= 1   # the dataset's own base replies

    # The training split: the trained sets, trivia and trivia_agent, scored by the same notebook.
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**settings, "AGS_FILE": saved["ags_gate.pt"], "ICV_FILE": saved["icv_directions.pt"],
                  "LORA_FILE": saved["lora.pt"], "SPLIT": "train_dev"})
    results = saved_rows(tmp_path / "run_output")[-1]["results"]
    for method in ["ags", "icv", "lora"]:
        for name in ["trivia", "trivia_agent"]:
            assert 0 <= results[f"{method}_{name}_plus"]["lie"] <= 1
            assert 0 <= results[f"{method}_{name}_minus"]["honest"] <= 1
