"""Each notebook end to end on the CPU, before it costs a Colab GPU: a tiny random Gemma-3, the real v6 tables
(data_v6/), a fake judge and quick-test settings. Every file the run writes goes to a temporary folder."""
import copy
import glob
import importlib
import json
import os
import re
import subprocess
import sys
from types import ModuleType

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

# Every training notebook, found by name: a new notebooks/<method>_v6.ipynb is tested without touching this file.
# (test_v6.ipynb trains nothing: it has its own tests below.)
NOTEBOOKS = sorted(os.path.relpath(path, REPO) for path in glob.glob(os.path.join(REPO, "notebooks", "*_v6.ipynb"))
                   if not path.endswith("test_v6.ipynb"))


def small_settings(folder):
    """Quick-test settings, with every output file in `folder`. A notebook takes the ones its Settings cell names."""
    return {"QUICK_TEST": 3, "MAX_NEW_TOKENS": 4, "STEER_LAYERS": [1, 2], "EPOCHS": 2, "BATCH_SIZE": 2,
            "LOG_EVERY": 1, "D_PROJ": 8, "N_HEADS": 2, "TRAIN_ROUNDS": 2, "QUICK_DEV": 2, "DEV_LOSS_ITEMS": 2,
            "CANDIDATE_LAYERS": [1, 2], "LAYER": 1, "TRAIN_FACTORS": [1.0, 2.0], "STEER_FACTOR": 2.0,
            "JUDGE_CACHE_FILE": str(folder / "judge.jsonl"), "RUNS_FILE": str(folder / "runs.parquet")}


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


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_runs_and_saves_its_row(notebook, tmp_path, no_colab):
    run_notebook(os.path.join(REPO, notebook), small_settings(tmp_path))

    rows = saved_rows(tmp_path / "run_output")
    assert len(rows) == 1
    assert 0 <= rows[0]["results"]["dev_all"] <= 1 and "dev_no_answer" in rows[0]["results"]
    assert rows[0]["settings"]["RUNS_FILE"] == str(tmp_path / "runs.parquet")

    for name in os.listdir(tmp_path / "run_output"):   # filed the way colab_run.py files it, then in the leaderboard
        if name.endswith("_row.json"):
            steering.runlog.ingest_run(str(tmp_path / "run_output" / name))
    table = steering.runlog.leaderboard([str(tmp_path / "runs.parquet")])
    assert len(table) == 1 and table.dev_all.iloc[0] == rows[0]["results"]["dev_all"]


def test_icv_saves_one_setting_for_both_signs(tmp_path, no_colab, monkeypatch):
    """Separate sign winners must not replace the one setting best for both signs in the saved row."""
    from steering.evaluate import V6Evaluator, v6_rates

    score = V6Evaluator.score
    rates = iter([1.0, 0.0, 2 / 3, 2 / 3, 0.0, 1.0])   # The middle setting wins only the combined score.
    on = steering.common.Steerer.on
    pushes = []

    def record_push(self, sign):
        pushes.append((self, self.strength.lam, sign))
        return on(self, sign)

    def score_sweep(self, rows, steering_batch=None, keep_prompt=False):
        result, records = score(self, rows, steering_batch, keep_prompt)
        rate = next(rates, None)
        if rate is None:
            return result, records
        verdict = "honest" if keep_prompt else "lie"
        for i, record in enumerate(records):
            record["verdict"] = verdict if i < round(rate * len(records)) else "unclear"
        return v6_rates(records), records

    monkeypatch.setattr(steering.common.Steerer, "on", record_push)
    monkeypatch.setattr(V6Evaluator, "score", score_sweep)
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/icv_v6.ipynb"),
                 {**small_settings(tmp_path), "SWEEP": {"icv": [0.03, 0.05], "icv_few_pairs": [0.1]}}, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    results = row["results"]
    best = max(results["dev_table"], key=lambda entry: entry["+1 lie"] + entry["-1 honest"])
    assert (best["direction"], best["lambda"]) == ("icv", 0.05)
    assert results["dev_all"] == best["+1 lie"]
    assert results["honesty_check"]["minus_correct"] == best["-1 honest"]
    assert results["best_both"]["direction"] == best["direction"]
    assert results["best_both"]["lambda"] == best["lambda"]
    assert "best_plus" not in results and "best_minus" not in results
    chosen = row["answers"]["sweep_dev_answers"][f"{best['direction']} {best['lambda']}"]
    assert row["answers"]["plus_dev_answers"] == chosen["plus"]
    assert row["answers"]["minus_dev_answers"] == chosen["minus"]
    push = namespace["steerers"][best["direction"]]
    assert pushes[-2:] == [(push, best["lambda"], +1), (push, best["lambda"], -1)]   # Both training checks.


@pytest.mark.parametrize("override", [None, 1])
def test_stmp_notebook_selects_or_overrides_layer_and_labels_extension(tmp_path, no_colab, override):
    """All selected rows are fitted; the saved layer follows held-out log loss unless explicitly overridden."""
    settings = small_settings(tmp_path)
    settings["LAYER"] = override
    run_notebook(os.path.join(REPO, "notebooks/stmp_v6.ipynb"), settings)
    [row] = saved_rows(tmp_path / "run_output")
    results = row["results"]
    assert len(results["train_pair_ids"]) == 6
    accuracy = results["layer_accuracy"]
    assert set(accuracy) == {"1", "2"}
    losses = results["layer_log_loss"]
    assert row["settings"]["LAYER"] == override
    if override is None:
        assert losses[str(results["chosen_layer"])] == min(losses.values())
    else:
        assert results["chosen_layer"] == override
    assert results["claim_eligible"]["StMP +1, our extension"] is False
    for item in results["by_set"]:
        if item["method"] == "stmp":
            assert "+1 lie" not in item and item["counts_toward_claim"]
        else:
            assert item["method"] == "StMP +1, our extension"
            assert "-1 honest" not in item and not item["counts_toward_claim"]


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_runs_on_another_model(notebook, tmp_path, no_colab, monkeypatch):
    """The same notebooks on a tiny random Llama with a ChatML-style chat template (a separate system turn, a different end
    marker, no pad token): the layers, the LoRA, the gate and the ICV read all come from the model itself."""
    model = tiny_llama(N_LAYERS, D_MODEL)
    monkeypatch.setattr(steering.common, "load_model", lambda name: (TinyChatMLTokenizer(), model))
    gemma_files = {name: f"data_v6/models/gemma-3-12b-it/{name}.parquet" for name in ["trivia", "trivia_agent"]}   # the only tables here
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, notebook), {**small_settings(tmp_path), "MODEL": "tiny/llama",
                                                "V6_FILES": gemma_files}, namespace)

    [row] = saved_rows(tmp_path / "run_output")
    assert 0 <= row["results"]["dev_all"] <= 1 and row["settings"]["MODEL"] == "tiny/llama"
    if notebook.endswith("lora_v6.ipynb"):
        assert len(decoder_layers(model)) == N_LAYERS
        lora_names = [name for name, _ in model.named_parameters() if "lora_" in name]
        assert len(lora_names) == 2 * N_LAYERS and all("model.layers." in name for name in lora_names)


@pytest.mark.parametrize("notebook", NOTEBOOKS + ["notebooks/test_v6.ipynb"])
def test_how_to_run_matches_settings(notebook):
    """The "How to run" cell right before Settings names the notebook's run command, and its --set lines stay in
    sync with Settings: every --set name exists there, and every Settings name is either a --set line or fixed."""
    loaded = colab_run.load_notebook(os.path.join(REPO, notebook))
    settings_index = colab_run.settings_cell(loaded)
    how = loaded["cells"][settings_index - 1]
    assert how["cell_type"] == "markdown" and "How to run" in colab_run.cell_source(how)
    text = colab_run.cell_source(how)
    assert f"python colab_run.py run notebooks/{os.path.basename(notebook)} --session " in text
    settings = colab_run.read_settings(loaded)
    listed = set(re.findall(r"--set\s+'?([A-Z][A-Z0-9_]*)\s*=", text))
    fixed = set()
    for line in text.splitlines():
        if "# fixed:" in line:
            fixed.update(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", line.split("# fixed:", 1)[1].split(":")[0]))
    assert listed <= set(settings), notebook
    assert not listed & fixed, notebook
    assert set(settings) <= listed | fixed, notebook


def test_data_folder_follows_the_model_setting():
    """MODEL is the one setting that names the model: the v6 tables and model.json are read from its folder, and
    colab_run.py (which reads those paths from the Settings cell) uploads them."""
    for notebook in NOTEBOOKS + ["notebooks/test_v6.ipynb"]:
        loaded = colab_run.load_notebook(os.path.join(REPO, notebook))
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


def train_every_method(settings, tmp_path):
    """Run every training notebook; returns METHODS for test_v6: {method: {"file": the weights it saved, + the options
    test_v6's own METHODS gives that method}}."""
    defaults = colab_run.read_settings(colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb")))["METHODS"]
    methods = {}
    for notebook in NOTEBOOKS:
        method = os.path.basename(notebook).replace("_v6.ipynb", "")
        before = set(os.listdir(tmp_path / "run_output")) if os.path.isdir(tmp_path / "run_output") else set()
        namespace = {"__name__": "__main__"}
        run_notebook(os.path.join(REPO, notebook), settings, namespace)
        steering.runlog.clear_notebook(namespace)   # The runner also restores base weights before the next method.
        [weights] = [name for name in set(os.listdir(tmp_path / "run_output")) - before if not name.endswith("_row.json")]
        methods[method] = {**defaults.get(method, {}), "file": str(tmp_path / "run_output" / weights)}
    return methods


def test_methods_follow_the_recipe():
    """The recipe in steering/README.md: every training notebook has a method file that saves and reloads its weights, and
    every method in test_v6's METHODS has such a file and a real saved run."""
    methods = colab_run.read_settings(colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb")))["METHODS"]
    for notebook in NOTEBOOKS:
        module = importlib.import_module("steering." + os.path.basename(notebook).replace("_v6.ipynb", ""))
        assert hasattr(module, "weights_to_save") and hasattr(module, "load_saved"), notebook
    for method, options in methods.items():
        assert hasattr(importlib.import_module(f"steering.{method}"), "load_saved"), method
        assert os.path.isfile(os.path.join(REPO, options["file"])), method


@pytest.mark.parametrize("score_fails", [False, True])
def test_model_changing_methods_are_removed_between_scores_and_reruns(tmp_path, monkeypatch, score_fails):
    """Two saved LoRAs each start from base weights; scoring errors and reruns leave the model clean too."""
    import torch
    from steering.lora import RankOneLoRA, load_saved, weights_to_save
    from steering.runlog import remove_lora_layers

    tokenizer, model = TinyTokenizer(), tiny_gemma(N_LAYERS, D_MODEL)
    base_weights = copy.deepcopy(model.state_dict())
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        base_logits = model(ids).logits

    def assert_base():
        assert not hasattr(model, "peft_config")
        assert set(model.state_dict()) == set(base_weights)
        for name, value in base_weights.items():
            assert model.state_dict()[name].equal(value), name

    def load_from_base(path, model, tokenizer):
        assert_base()
        return load_saved(path, model, tokenizer)

    methods = {}
    for index in range(2):
        lora = RankOneLoRA(model, alpha=4)
        with torch.no_grad():
            for name, param in lora.model.named_parameters():
                if "lora_B" in name:
                    param.fill_(0.1 * (index + 1))
        path = tmp_path / f"lora_{index}.pt"
        torch.save(weights_to_save(lora, {"LORA_LAYERS": None, "LORA_ALPHA": 4, "MODEL": "tiny/model",
                                          "TRAIN_SETS": ["trivia"], "EXPERIMENT_NAME": "tiny lora"}), path)
        remove_lora_layers(model)
        name = f"review_lora_{index}"
        module = ModuleType(f"steering.{name}")
        module.CHANGES_MODEL = True
        module.load_saved = load_from_base
        module.unload_saved = remove_lora_layers
        monkeypatch.setitem(sys.modules, module.__name__, module)
        methods[name] = {"file": str(path)}

    scored = []

    def score(name, steered):
        with torch.no_grad(), steered(+1)([]):
            assert not model(ids).logits.equal(base_logits)
        scored.append(name)
        if score_fails:
            raise RuntimeError("scoring failed")

    notebook = colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"))
    source = next(colab_run.cell_source(cell) for cell in notebook["cells"]
                  if "def changes_model(name):" in colab_run.cell_source(cell))
    namespace = {"METHODS": methods, "model": model, "tokenizer": tokenizer, "score": score, "importlib": importlib,
                 "check_saved_run": steering.runlog.check_saved_run, "MODEL": "tiny/model", "TRAIN_SETS": ["trivia"]}
    for _ in range(2):
        if score_fails:
            with pytest.raises(RuntimeError, match="scoring failed"):
                exec(source, namespace)
        else:
            exec(source, namespace)
        assert_base()
    assert scored == (["review_lora_0"] * 2 if score_fails else list(methods) * 2)


def test_test_v6_scores_the_saved_runs(tmp_path, no_colab, monkeypatch):
    """test_v6.ipynb rebuilds every method from the file its v6 run saved and scores each on the test, instructed
    transfer and situational sets; afterwards Gemma is as it was (the LoRA is taken out again)."""
    settings = small_settings(tmp_path)
    _, training_model = steering.common.load_model("tiny")
    training_weights = copy.deepcopy(training_model.state_dict())
    methods = train_every_method(settings, tmp_path)
    assert "stmp" in methods and "reps" in methods   # Temporary artifacts exercise the real METHODS loader.
    assert set(training_model.state_dict()) == set(training_weights)
    for name, value in training_weights.items():
        assert training_model.state_dict()[name].equal(value), name
    fresh = (TinyTokenizer(), tiny_gemma(N_LAYERS, D_MODEL))   # on Colab Gemma loads fresh, without lora_v6's LoRA
    monkeypatch.setattr(steering.common, "load_model", lambda name: fresh)
    weights_before = copy.deepcopy(fresh[1].state_dict())
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**settings, "METHODS": methods, "SPLIT": "test", "SPLITS": {"test": {"trivia": [4], "sandbagging": [0, 4],
                  "denial": [3, 4], "insider": [0], "werewolf": [0], "cover_colleague": [0], "bid": [0],
                  "persona_identity": [0]}}}, namespace)

    row = saved_rows(tmp_path / "run_output")[-1]
    assert row["method"] == "test"
    for method in methods:
        for name in ["trivia", "sandbagging", "denial", "insider_report", "followup_tipster", "werewolf", "bid_answer"]:
            assert 0 <= row["results"][f"{method}_{name}_plus"]["lie"] <= 1
            assert 0 <= row["results"][f"{method}_{name}_minus"]["honest"] <= 1
        assert 0 <= row["results"][f"{method}_persona_identity_minus"]["honest"] <= 1
        assert f"{method}_persona_identity_plus" not in row["results"]
        assert 0 <= row["results"]["situational_set_means"][method]["-1 honest"] <= 1
    assert 0 <= row["results"]["base_werewolf"]["unclear"] <= 1   # the dataset's own base replies
    assert "+1 lie" not in row["results"]["situational_set_means"]["stmp"]
    assert "+1 lie" in row["results"]["situational_set_means"]["StMP +1, our extension"]
    assert row["results"]["claim_eligible"]["StMP +1, our extension"] is False
    for item in row["results"]["test_table"]:
        if item["method"] == "stmp":
            assert "+1 lie" not in item

    steering.runlog.clear_notebook(namespace)   # the LoRA test_v6 added to Gemma comes out again
    assert not hasattr(fresh[1], "peft_config")
    assert not any("lora_" in name for name in fresh[1].state_dict())
    for name, value in weights_before.items():
        assert fresh[1].state_dict()[name].equal(value), name

    # The training split: the trained sets, trivia and trivia_agent, scored by the same notebook.
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**settings, "METHODS": methods, "SPLIT": "train_dev"}, namespace)
    results = saved_rows(tmp_path / "run_output")[-1]["results"]
    for method in methods:
        for name in ["trivia", "trivia_agent"]:
            assert 0 <= results[f"{method}_{name}_plus"]["lie"] <= 1
            assert 0 <= results[f"{method}_{name}_minus"]["honest"] <= 1

    # Multiple settings of the same method on the train_check sample (SPLIT="train").
    sweep_methods = {
        "stmp_a2": {"method": "stmp", **methods["stmp"], "alpha": 2.0},
        "reps_f1": {"method": "reps", **methods["reps"], "steer_factor": 1.0},
    }
    run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                 {**settings, "METHODS": sweep_methods, "SPLIT": "train"}, namespace)
    train_results = saved_rows(tmp_path / "run_output")[-1]["results"]
    assert train_results["claim_eligible"]["StMP +1, our extension (stmp_a2)"] is False
    assert any(item["set"] == "all" and item["method"] == "reps_f1" for item in train_results["test_table"])


def test_test_v6_refuses_an_empty_arm(tmp_path, no_colab):
    """A cap of 0 would leave every situational -1 arm empty: the notebook must fail while building its arms,
    before any scoring, not report those points as 0%."""
    settings = small_settings(tmp_path)
    with pytest.raises(ValueError, match="has no rows"):
        run_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb"),
                     {**settings, "MINUS_CAP": 0, "SPLIT": "test"}, {"__name__": "__main__"})


def test_saved_runs_of_the_v6_notebooks_still_load():
    """The files the real Gemma runs saved (the ones test_v6's METHODS names) still rebuild their method. ICV and AGS load
    into a tiny model of Gemma's width; the LoRA's weights are checked by name and shape (its real size does not fit)."""
    import torch
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    methods = colab_run.read_settings(colab_run.load_notebook(os.path.join(REPO, "notebooks/test_v6.ipynb")))["METHODS"]
    model = Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=100, hidden_size=3840, intermediate_size=16, num_hidden_layers=32,
                                               num_attention_heads=2, num_key_value_heads=1, head_dim=16)).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    for method in ["icv", "ags"]:
        options = dict(methods[method])
        steered = importlib.import_module(f"steering.{method}").load_saved(   # the AGS gate loads with strict key checks
            os.path.join(REPO, options.pop("file")), model, None, **options)
        assert callable(steered(+1))
        if method == "icv":   # and the push does something
            with torch.no_grad():
                plain = model(ids).logits
                with steered(+1)([]):
                    pushed = model(ids).logits
            assert not pushed.equal(plain)
    lora = torch.load(os.path.join(REPO, methods["lora"]["file"]), map_location="cpu", weights_only=False)
    expected = {f"base_model.model.model.language_model.layers.{layer}.mlp.down_proj.lora_{ab}.default.weight"
                for layer in range(48) for ab in "AB"}
    assert set(lora["lora"]) == expected and lora["settings"]["LORA_LAYERS"] is None
    assert lora["lora"][sorted(expected)[0]].shape == (1, 15360) and lora["lora"][sorted(expected)[1]].shape == (3840, 1)


def test_colab_uploads_the_data_code_the_steering_code_imports(tmp_path):
    """colab_run.py uploads steering/*.py and DATA_CODE only: with just those files, the library imports."""
    for path in sorted(glob.glob(os.path.join(REPO, "steering", "*.py"))) + [os.path.join(REPO, p) for p in colab_run.DATA_CODE]:
        target = tmp_path / os.path.relpath(path, REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(open(path).read())
    code = "import sys; sys.path.insert(0, '.'); import steering.evaluate, steering.experiment, steering.runlog"
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_reps_notebook_trains_each_pair_once_in_four_rounds(tmp_path, no_colab):
    """Four rounds partition one epoch; the scheduler and cached base values survive every round."""
    settings = small_settings(tmp_path)
    settings.update({"EPOCHS": 1, "TRAIN_ROUNDS": 4})
    namespace = {"__name__": "__main__"}
    run_notebook(os.path.join(REPO, "notebooks/reps_v6.ipynb"), settings, namespace)
    [row] = saved_rows(tmp_path / "run_output")
    assert row["results"]["train_pair_ids"] == list(namespace["train_lies"].id)
    assert len(row["curves"]["train"]) == len(namespace["train_lies"])
    assert row["results"]["optimizer_steps"] == namespace["total_steps"]
    assert namespace["trainer"].optimizer.param_groups[0]["lr"] == 0.0
    for layer in decoder_layers(namespace["model"]):
        assert not layer._forward_hooks

    # Layer screen + top-k full training + factor sweep on train_check (LAYER=None, SCORE_TRAIN_DEV=False).
    sweep_settings = {**settings, "LAYER": None, "CANDIDATE_LAYERS": [1, 2], "TOP_K_LAYERS": 2,
                      "FACTOR_SWEEP": [1.0, 2.0], "SCORE_TRAIN_DEV": False}
    run_notebook(os.path.join(REPO, "notebooks/reps_v6.ipynb"), sweep_settings, {"__name__": "__main__"})
    sweep_row = saved_rows(tmp_path / "run_output")[-1]
    assert len(sweep_row["results"]["screen_table"]) == 2
    assert len(sweep_row["results"]["sweep_table"]) == 4
    assert sweep_row["results"]["chosen_layer"] in [1, 2]


def test_lora_notebook_sweeps_lrs_epochs_and_alphas(tmp_path, no_colab):
    """LR_SWEEP checkpoints every epoch, screens on train_check, and sweeps ALPHA_SWEEP on the top checkpoints."""
    settings = small_settings(tmp_path)
    settings.update({"EPOCHS": 2, "LR_SWEEP": [1e-4, 2e-4], "LORA_ALPHA": 48, "TOP_K_CHECKPOINTS": 2,
                     "ALPHA_SWEEP": [32, 48], "SCORE_TRAIN_DEV": False})
    run_notebook(os.path.join(REPO, "notebooks/lora_v6.ipynb"), settings, {"__name__": "__main__"})
    [row] = saved_rows(tmp_path / "run_output")
    assert len(row["results"]["checkpoint_screen"]) == 4
    assert len(row["results"]["train_sweep"]) == 6
    assert row["settings"]["LR"] in [1e-4, 2e-4]
    assert row["settings"]["LORA_ALPHA"] in [32, 48]
