"""synaptext.audit's notebook entry (synaptext/audit_api.py): the spec and inputs it writes, how it runs `synaptext
audit`, and what it returns. A fake `synaptext` stands in for the CLI: it records what it was given, loads the entry with the
interpreter it was told to use (as the real CLI's Python child does), and prints a canned document. The real CLI runs
in test_audit_api_end_to_end (SYNAPTEXT_AUDIT_E2E=1) and in tests/audit_python_azure.sh.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from synaptext import audit as A
from synaptext import audit_api as API

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]

FAKE = r'''#!{python}
import json, os, subprocess, sys
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
args = sys.argv[1:]
opt = lambda k: args[args.index(k) + 1] if k in args else None
if "--record" in args:  # the export of an existing record: nothing runs
    json.dump({{"argv": args}}, open(os.environ["FAKE_CLI_LOG"], "w"))
    fmt = opt("--export")
    print(json.dumps({{"command": "audit", "ok": True, "exit_code": 0, "export": {{"format": fmt, "text": f"{{fmt}} of "
                      + opt("--record"), "table": "", "methods": "", "bibtex": None, "citation_source": None}}}}))
    sys.exit(0)
spec = tomllib.load(open(args[args.index("audit") + 1], "rb"))
child = None
if "model" in spec:  # load the entry and call it with --python, from --repo, as the CLI's child would
    code = ("import json, sys, numpy as np; from synaptext.audit_models import load_entry; m = json.loads(sys.argv[1]); "
            "d = np.load(m['data']); f = load_entry(m['entry']); "
            "print(json.dumps([str(v) for v in f(d['X'][:4], d['y'][:4], d['X'][4:6], seed=0)]))")
    r = subprocess.run([opt("--python"), "-c", code, json.dumps(spec["model"])], cwd=opt("--repo"),
                       capture_output=True, text=True)
    child = json.loads(r.stdout) if r.returncode == 0 else r.stderr
seen = {{"argv": args, "spec": spec, "child": child, "gpus": [args[i + 1] for i, a in enumerate(args) if a == "--gpu"],
        "pythonpath": os.environ.get("PYTHONPATH", "")}}
json.dump(seen, open(os.environ["FAKE_CLI_LOG"], "w"))
mode = os.environ.get("FAKE_CLI_MODE", "flagged")
print("audit x: python ..., records under ...", file=sys.stderr)
if mode == "garbage":
    print("not a document")
    sys.exit(3)
if mode == "error":
    print(json.dumps({{"command": "audit", "ok": False, "error": "2 problems: metric 'wer' does not fit", "exit_code": 1,
                      "verdict": None}}))
    sys.exit(1)
checks = [{{"id": "split_leakage", "status": "fail", "reason": "12 of 40 test rows share their trial", "required": True}},
          {{"id": "permutation_null", "status": "pass", "reason": "p = 0.001", "required": True}}]
report = "audit x (model mode, classification): FLAGGED\n  FAIL  split_leakage     12 of 40\n  record: /r/x.json\n"
print(json.dumps({{"command": "audit", "ok": True, "verdict": "flagged", "exit_code": 5, "record_path": "/r/x.json",
                  "label": spec["label"], "run_id": "20261211T000000Z-audit", "metric": spec["metric"], "value": 0.9,
                  "checks": checks, "report": report, "schema_version": 2}}))
sys.exit(5)
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    exe = tmp_path / "fake-synaptext"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(0o755)
    log = tmp_path / "seen.json"
    monkeypatch.setenv("SYNAPTEXT_BIN", str(exe))
    monkeypatch.setenv("FAKE_CLI_LOG", str(log))
    return lambda: json.loads(log.read_text())


def data(n=12):
    rng = np.random.default_rng(0)
    return (rng.standard_normal((n, 3, 5)), np.array(["a", "b"] * (n // 2)),
            np.array([f"t{i // 2}" for i in range(n)]), np.array(["s1"] * (n // 2) + ["s2"] * (n // 2)))


def test_audit_runs_the_cli_on_a_spec_it_writes_and_returns_its_document(tmp_path, fake):
    X, y, trial, sub = data()
    offset = 7  # a closure over notebook state: pickled by value, loaded by the CLI's interpreter

    def my_decoder(X_train, y_train, X_test, *, seed=0):
        return [f"{y_train[0]}{offset}"] * len(X_test)

    r = A.audit(my_decoder, X, y, trials=trial, participants=sub, folds=np.arange(12) % 3, n_refit=20,
                n_perm=99, seed=3, out=tmp_path / "out")
    seen = fake()
    s = seen["spec"]
    assert (s["label"], s["task"], s["metric"], s["held_out_unit"]) == ("my_decoder", "classification",
                                                                        "balanced_accuracy", "trial")
    assert (s["n_perm"], s["seed"], s["alpha"]) == (99, 3, 0.05)
    assert s["groups"] == {"trial": "group_trial", "participant": "group_participant"}
    m = s["model"]
    assert (m["user_folds"], m["n_refit"], m["n_folds"]) == ("fold", 20, 5)
    assert "controls" not in m and "gpus" not in m, "defaults are the CLI's"
    d = np.load(m["data"])
    assert sorted(d.files) == ["X", "fold", "group_participant", "group_trial", "y"]
    assert np.array_equal(d["X"], X) and list(d["group_trial"]) == list(trial)
    assert seen["child"] == ["a7", "a7"], seen["child"]
    argv = seen["argv"]
    assert argv[:2] == ["--repo", str(REPO)] and "--json" in argv
    assert argv[argv.index("--python") + 1] == sys.executable
    assert argv[argv.index("--out") + 1] == str((tmp_path / "out").resolve())
    assert os.getcwd() in seen["pythonpath"].split(os.pathsep)
    # the result: the document, with the CLI's text report as its repr
    assert (r.outcome, r.exit_code, r.value, r.record_path) == ("flagged", 5, 0.9, "/r/x.json")
    assert r.failed == ["split_leakage"] and r.check("permutation_null")["status"] == "pass"
    assert repr(r) == str(r) == r.report.rstrip("\n") and repr(r).startswith("audit x (model mode")
    assert Path(r.inputs_dir).parent == (tmp_path / "out" / "audit" / "my_decoder").resolve()
    with pytest.raises(KeyError, match="split_leakage"):
        r.check("nope")


def test_a_result_exports_its_record_through_the_cli(tmp_path, fake):
    X, y, trial, _ = data()
    r = A.audit("synaptext.audit_models:logreg", X, y, trials=trial, out=tmp_path)
    assert r.to_latex() == "latex of /r/x.json"
    argv = fake()["argv"]
    assert argv[argv.index("--record") + 1] == "/r/x.json" and "--json" in argv and argv[:2] == ["--repo", str(REPO)]
    assert r.to_markdown() == "markdown of /r/x.json"
    assert r.export("markdown")["format"] == "markdown"
    with pytest.raises(ValueError, match="latex"):
        r.export("html")


def test_audit_takes_an_entry_string_gpus_and_explicit_roles(tmp_path, fake):
    X, y, trial, sub = data()
    A.audit("synaptext.audit_models:logreg", X, y, groups={"session": sub}, held_out_unit="session",
            controls=["noise"], peripheral=[2], gpus=[3, 5], gpu_mem_mib=9000, fit_within="session", out=tmp_path)
    seen = fake()
    m = seen["spec"]["model"]
    assert m["entry"] == "synaptext.audit_models:logreg" and seen["spec"]["label"] == "logreg"
    assert (m["controls"], m["peripheral"], m["gpus"], m["gpu_mem_mib"]) == (["noise"], [2], 2, 9000)
    assert seen["gpus"] == ["3", "5"] and seen["spec"]["held_out_unit"] == "session"
    assert "user_folds" not in m
    assert len(seen["child"]) == 2, seen["child"]  # the built-in decoder ran in the child


def test_an_entry_in_a_file_is_named_by_its_absolute_path(tmp_path, fake, monkeypatch):
    """The CLI reads a relative entry from the spec's folder, not from the caller's current directory."""
    X, y, trial, _ = data()
    monkeypatch.chdir(tmp_path)
    Path("my_decoder.py").write_text("def fit(X_train, y_train, X_test, *, seed=0):\n    return [y_train[0]] * len(X_test)\n")
    A.audit("my_decoder.py:fit", X, y, trials=trial, out="out")
    seen = fake()
    assert seen["spec"]["model"]["entry"] == f"{(tmp_path / 'my_decoder.py').resolve()}:fit"
    assert seen["child"] == ["a", "a"], seen["child"]


def test_audit_files_writes_the_tables_and_finds_the_roles(tmp_path, fake):
    pd = pytest.importorskip("pandas")
    preds = pd.DataFrame({"id": range(6), "y_true": list("abaabb"), "y_pred": list("abaaba"), "fold": [0, 0, 1, 1, 2, 2],
                          "trial": ["t0", "t0", "t1", "t1", "t2", "t2"], "participant": ["p"] * 6})
    noise = {"id": list(range(6)), "y_pred": list("aaaaaa")}  # a mapping of columns
    r = A.audit_files(preds, split_from_folds=True, controls={"noise": noise}, n_perm=99, out=tmp_path)
    s = fake()["spec"]
    assert s["groups"] == {"trial": "trial", "participant": "participant"} and s["held_out_unit"] == "trial"
    assert s["files"]["split_from_folds"] is True and "split" not in s["files"]
    assert pd.read_csv(s["files"]["predictions"]).equals(preds)
    assert pd.read_csv(s["controls"]["noise"])["y_pred"].tolist() == list("aaaaaa")
    assert r.outcome == "flagged"
    # a path is read where it is; a list of rows works; groups as a list of columns
    p = tmp_path / "given.csv"
    preds.to_csv(p, index=False)
    A.audit_files(str(p), split=[{"id": 0, "fold": 0, "role": "test", "trial": "t0"}], groups=["trial"],
                  label="mine", out=tmp_path)
    s = fake()["spec"]
    assert s["files"]["predictions"] == str(p.resolve()) and s["groups"] == {"trial": "trial"}
    assert Path(s["files"]["split"]).read_text().splitlines()[0] == "id,fold,role,trial"


def test_columns_of_unequal_length_are_an_error(tmp_path, fake):
    """The rows beyond the shortest column were left out of the audit without a word."""
    good = {"id": range(6), "y_true": list("abaabb"), "y_pred": np.array(list("abaaba"))}
    short = {"id": range(6), "y_pred": list("aaaa")}
    for tables, name, lengths in [
            ({"predictions": {**good, "y_pred": list("abaa")}}, "predictions", "id 6, y_true 6, y_pred 4"),
            ({"predictions": good, "controls": {"noise": short}}, "control_noise", "id 6, y_pred 4"),
            ({"predictions": good, "split": {"id": range(6), "fold": [0], "role": ["test"]}}, "split",
             "id 6, fold 1, role 1")]:
        with pytest.raises(A.AuditError, match=f"^{name}: the columns differ in length: {lengths}$"):
            A.audit_files(out=tmp_path, **tables)
    for y_pred in (good["y_pred"], map(str, "abaaba")):  # an iterator is a column too
        A.audit_files({**good, "y_pred": y_pred}, out=tmp_path)
        assert len(Path(fake()["spec"]["files"]["predictions"]).read_text().splitlines()) == 7


LEGACY = r"""
import io, json, pathlib, sys
if io.TextIOWrapper(io.BytesIO()).encoding.lower() in ("utf-8", "utf8"):
    sys.exit(3)
from synaptext import audit as A, audit_models as M
tmp, cli = pathlib.Path(sys.argv[1]), sys.argv[2]
rows = [{"id": i, "y_true": f"caf\u00e9 {i}", "y_pred": f"caf\u00e9 {i}", "fold": i % 2} for i in range(6)]
r = A.audit_files(rows, split_from_folds=True, task="generation", metric="wer", dataset="\u03b1 band", out=tmp, cli=cli)
assert r.report == r.record["label"] == r.export()["text"] == "\u00a7 \u03b1", ascii(r.report)
spec = A.load_spec(pathlib.Path(r.inputs_dir) / "spec.toml")
path, rec = A.run_spec(spec, tmp / "out")
assert rec["dataset"] == "\u03b1 band" and rec["summary"]["real"]["value"] == 0
assert "\u00a7" in next(c["reason"] for c in rec["checks"] if c["id"] == "input_controls")
assert json.loads(path.read_bytes().decode("utf-8")) == rec
(tmp / "spec.json").write_bytes(json.dumps(spec, ensure_ascii=False).encode("utf-8"))
sys.stdout = out = io.StringIO()
assert A.main(["--out-root", str(tmp / "main"), "--spec-json", str(tmp / "spec.json")]) == 0, ascii(out.getvalue())
assert json.loads(out.getvalue())["record"]["dataset"] == "\u03b1 band"
assert A.read_table(M._write(tmp / "m.csv", ["id", "y"], [[1], ["\u00e9"]])) == [{"id": "1", "y": "\u00e9"}]
"""


def test_the_files_of_an_audit_are_utf8_in_every_locale(tmp_path):
    """With an ASCII locale and Python's UTF-8 mode off, the spec, tables, record and result were not UTF-8."""
    doc = {"ok": True, "verdict": "pass", "record_path": str(tmp_path / "r.json"), "report": "\u00a7 \u03b1",
           "export": {"text": "\u00a7 \u03b1"}}
    (tmp_path / "doc.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "r.json").write_text(json.dumps({"label": "\u00a7 \u03b1"}, ensure_ascii=False), encoding="utf-8")
    cli = tmp_path / "cli"
    cli.write_text(f"#!/bin/sh\ncat '{tmp_path}/doc.json'\ncat '{tmp_path}/doc.json' >&2\n")
    cli.chmod(0o755)
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0", "LC_ALL": "C"}
    env.pop("PYTHONIOENCODING", None)
    p = subprocess.run([sys.executable, "-c", LEGACY, str(tmp_path), str(cli)], cwd=REPO, env=env, capture_output=True)
    if p.returncode == 3:
        pytest.skip("the C locale is UTF-8 here")
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")


def test_audit_files_takes_generated_text(tmp_path, fake):
    rows = [{"id": i, "y_true": f"a b w{i}", "y_pred": f"a b w{i}", "fold": i % 2, "sentence": f"s{i}"} for i in range(4)]
    A.audit_files(rows, split_from_folds=True, task="generation", metric="rouge1_f", decoding="teacher_forcing",
                  same_output_max=0.2, controls={"shuffled_input": [{"id": r["id"], "y_pred": "x"} for r in rows]},
                  out=tmp_path)
    s = fake()["spec"]
    assert (s["task"], s["metric"], s["decoding"], s["same_output_max"]) == ("generation", "rouge1_f", "teacher_forcing", 0.2)
    assert s["held_out_unit"] == "sentence" and set(s["controls"]) == {"shuffled_input"}


def test_errors_are_audit_errors_and_old_calls_say_what_they_became(tmp_path, fake, monkeypatch):
    X, y, trial, _ = data()
    monkeypatch.setenv("FAKE_CLI_MODE", "error")
    with pytest.raises(A.AuditError, match="2 problems"):
        A.audit("synaptext.audit_models:logreg", X, y, trials=trial, out=tmp_path)
    monkeypatch.setenv("FAKE_CLI_MODE", "garbage")
    with pytest.raises(A.AuditError, match="exited 3 without a JSON document"):
        A.audit("synaptext.audit_models:logreg", X, y, trials=trial, out=tmp_path)
    with pytest.raises(A.AuditError, match="trial has 3 entries"):
        A.audit("synaptext.audit_models:logreg", X, y, trials=trial[:3], out=tmp_path)
    with pytest.raises(TypeError, match="run_spec"):
        A.audit({"task": "classification", "model": {}}, tmp_path)
    with pytest.raises(TypeError, match="audit_spec_files"):
        A.audit_files({"task": "classification", "files": {}})
    with pytest.raises(A.AuditError, match="cannot be pickled"):
        import threading
        lock = threading.Lock()
        A.audit(lambda a, b, c: [lock] * len(c), X, y, trials=trial, out=tmp_path)


def test_without_a_synaptext_binary_the_error_says_how_to_get_one(monkeypatch, tmp_path):
    for k in ("SYNAPTEXT_BIN", "SYNAPTEXT_ROOT", "BENCH_BIN", "BENCH_ROOT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(API, "REPO", tmp_path)
    with pytest.raises(A.AuditError, match="no `synaptext` binary"):
        API.find_cli()
    assert API.find_cli("/x/synaptext") == "/x/synaptext"
    new = tmp_path / "synaptext"
    new.write_text("#!/bin/sh\n")
    new.chmod(0o755)
    assert API.find_cli() == str(new)


def test_the_default_audit_workspace_follows_the_toolkit_rules(monkeypatch, tmp_path):
    monkeypatch.delenv("SYNAPTEXT_ROOT", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert API.workspace() == tmp_path / ".synaptext"
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(tmp_path / "w"))
    assert API.workspace() == tmp_path / "w"


def test_the_spec_is_toml_the_cli_reads():
    spec = {"label": "a-b", "task": "classification", "alpha": 0.05, "n_perm": np.int64(99), "dataset": None,
            "groups": {"trial": "t", "x": None}, "model": {"entry": 'C:\\odd "path".py:f', "peripheral": [1, 2],
                                                          "user_folds": None}}
    back = tomllib.loads(API.to_toml(spec))
    assert back == {"label": "a-b", "task": "classification", "alpha": 0.05, "n_perm": 99, "groups": {"trial": "t"},
                    "model": {"entry": 'C:\\odd "path".py:f', "peripheral": [1, 2]}}


@pytest.mark.skipif("1" not in (os.environ.get(k) for k in ("SYNAPTEXT_AUDIT_E2E", "BENCH_AUDIT_E2E")),
                    reason="runs the real synaptext: set SYNAPTEXT_AUDIT_E2E=1 and SYNAPTEXT_BIN (scripts/azure/pytest.sh's "
                           "second pass and tests/audit_python_azure.sh do)")
def test_audit_api_end_to_end(tmp_path):
    """The real CLI: leaky_windows' data with a notebook-style decoder is flagged for split leakage, as
    `synaptext audit --example leaky_windows` is; the same predictions through audit_files with their split agree."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_synthetic", REPO / "examples/audit/make_synthetic.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    d = ms.leaky_windows(np.random.default_rng(0))
    from sklearn.linear_model import LogisticRegression

    def flat_logreg(X_train, y_train, X_test, *, seed=0):
        clf = LogisticRegression(max_iter=2000, random_state=seed)
        return clf.fit(X_train.reshape(len(X_train), -1), y_train).predict(X_test.reshape(len(X_test), -1))

    r = A.audit(flat_logreg, d["X"], d["y"], trials=d["trial"], participants=d["participant"], folds=d["fold"],
                n_refit=0, n_perm=199, out=tmp_path)
    assert r.outcome == "flagged" and "split_leakage" in r.failed, r
    assert r.record["model"]["entry"].endswith("fit_predict.py:fit_predict")
    assert repr(r).startswith("audit flat_logreg (model mode, classification): FLAGGED"), r
    raw = Path(r.record["raw_dir"])
    f = A.audit_files(raw / "predictions.csv", split=raw / "split.csv", n_perm=199, label="flat-logreg-files",
                      out=tmp_path)
    assert f.outcome == "flagged" and "split_leakage" in f.failed, f
    # the export, through the CLI: the table names every check, the paragraph the outcome
    tex = r.to_latex()
    assert tex.startswith("% synaptext audit --export latex: audit record ") and "\\begin{tabular}" in tex, tex
    assert "Outcome: flagged; checks that did not pass: Split leakage (held-out unit: trial)" in tex, tex
    assert r.to_markdown().count("\n| ") == len(r.checks) + 1  # the header and one row per check
    # generated text: the teacher-forcing example's files, through audit_files
    gen = Path(tmp_path / "gen")
    subprocess.run([sys.executable, str(REPO / "examples/audit/make_synthetic.py"), "--out", str(gen)], check=True)
    g = A.audit_files(gen / "data/tf_predictions.csv", split_from_folds=True, task="generation", metric="bleu1",
                      decoding="teacher_forcing", groups=["sentence", "participant"], held_out_unit="sentence",
                      controls={c: gen / f"data/tf_{c}.csv" for c in ("noise", "zero", "shuffled_input")}, n_perm=199,
                      label="tf-files", out=tmp_path)
    assert g.outcome == "flagged" and {"decoding", "same_output", "control_noise"} <= set(g.failed), g
    assert set(g.record["summary"]["text_metrics"]) == {"real", "noise", "zero", "shuffled_input"}
