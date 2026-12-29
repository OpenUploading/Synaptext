"""The notebook entry to `synaptext audit`: audit a decoder, or a table of its predictions, from Python.

    from synaptext.audit import audit, audit_files
    result = audit(fit_predict, X, y, trials=trial_ids, participants=subject_ids)
    result                  # the report `synaptext audit` prints
    result.outcome          # "pass", "flagged" or "incomplete"

Both functions write the inputs (an .npz and a pickled fit_predict, or the prediction tables as CSV) and a spec into
`<out>/audit/<label>/inputs-<time>/`, then run the Rust CLI on it: `synaptext audit SPEC --json --python <this interpreter>`.
The checks, the controls, the record and the outcome are therefore those of `synaptext audit spec.toml`, computed by the same
code (crates/bench-cli/src/audit, synaptext/audit.py, synaptext/audit_models.py); nothing here judges anything. The
CLI runs this interpreter, so a fit_predict defined in a notebook, and the packages it uses, are available to it.

Which `synaptext`: the `cli` argument, else $SYNAPTEXT_BIN, else `synaptext` on PATH, else a
cargo build in this checkout (crates/bench-cli/target/{release,debug}/synaptext), else $SYNAPTEXT_ROOT/bin/synaptext.
Where records go: `out`, else the workspace `synaptext audit` uses ($SYNAPTEXT_ROOT, else ~/.synaptext). The older
variable names (BENCH_*) are read through the package's start (synaptext/__init__.py).
"""
from __future__ import annotations

import csv
import importlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
# Grouping roles found by name when `groups` is not given (file mode: columns; model mode: the keyword arguments).
ROLES = ("trial", "participant", "session", "sentence", "story")
OUTCOMES = ("pass", "flagged", "incomplete")


def _error(msg):
    from .audit import AuditError  # late: synaptext.audit imports this module at its end
    return AuditError(msg)


@dataclass(repr=False)
class AuditResult:
    """One finished audit. Its repr is the text report of `synaptext audit`; everything is plain Python (no DataFrames)."""
    outcome: str            # pass | flagged | incomplete
    checks: list            # [{"id", "status", "reason", "required", ...}], as in the record
    record_path: str        # <out>/audit/<label>/<run_id>.json
    report: str             # the CLI's text report
    label: str
    run_id: str
    metric: str
    value: float | None     # the real score
    exit_code: int          # what `synaptext audit` exits with: 0 pass, 5 flagged, 6 incomplete
    inputs_dir: str         # the spec and the inputs the audit read
    document: dict = field(default_factory=dict)  # the whole `--json` document
    cli: str = ""           # the `synaptext` that ran it, which export() runs again

    @property
    def record(self) -> dict:
        """The record, read from record_path."""
        return json.loads(Path(self.record_path).read_text(encoding="utf-8"))

    @property
    def failed(self) -> list:
        """Ids of the checks that failed."""
        return [c["id"] for c in self.checks if c.get("status") == "fail"]

    def check(self, cid: str) -> dict:
        """One check by id (e.g. "split_leakage")."""
        for c in self.checks:
            if c.get("id") == cid:
                return c
        raise KeyError(f"no check {cid!r}; the checks are {[c.get('id') for c in self.checks]}")

    def export(self, fmt: str = "latex") -> dict:
        """The record for a paper, from `synaptext audit --record RECORD --export FMT --json`: {"table", "methods", "bibtex",
        "citation_source", "text"}. fmt is "latex" or "markdown"."""
        return export_record(self.record_path, fmt, cli=self.cli or None)

    def to_latex(self) -> str:
        """A LaTeX table of every check, a Methods paragraph and the bench's BibTeX entry (in % comments)."""
        return self.export("latex")["text"]

    def to_markdown(self) -> str:
        """The same as to_latex(), in Markdown (a pipe table, the paragraph, a ```bibtex block)."""
        return self.export("markdown")["text"]

    def __repr__(self):
        return self.report.rstrip("\n")

    __str__ = __repr__

    def _repr_pretty_(self, p, cycle):  # IPython / Jupyter
        p.text(repr(self))


# ----------------------------------------------------------------------------- locating synaptext and the workspace
def find_cli(cli=None) -> str:
    """The `synaptext` binary this module runs (see the module docstring for the order)."""
    for c in (cli, os.environ.get("SYNAPTEXT_BIN")):
        if c:
            return str(c)
    on_path = shutil.which("synaptext")
    if on_path:
        return on_path
    root = os.environ.get("SYNAPTEXT_ROOT")
    for p in (REPO / "crates/bench-cli/target/release/synaptext", REPO / "crates/bench-cli/target/debug/synaptext",
              *([Path(root) / "bin" / "synaptext"] if root else [])):
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    raise _error("no `synaptext` binary: build it in this checkout (cargo build --release --manifest-path "
                 "crates/bench-cli/Cargo.toml), install the synaptext wheel, or pass cli=PATH / set SYNAPTEXT_BIN")


def workspace() -> Path:
    """Where `synaptext audit` writes records by default: $SYNAPTEXT_ROOT, else ~/.synaptext (crates/bench-cli/src/audit
    resolve_workspace)."""
    from .paths import default_workspace
    root = os.environ.get("SYNAPTEXT_ROOT")
    if root:
        return Path(root)
    return default_workspace(Path.home())


def _label(name) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(name)).strip("-.")
    return s or "audit"


def _inputs_dir(out: Path, label: str) -> Path:
    d = out / "audit" / label
    d.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=time.strftime("inputs-%Y%m%dT%H%M%SZ-", time.gmtime()), dir=d))


# ----------------------------------------------------------------------------- the spec
def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, (str, os.PathLike)):
        return json.dumps(str(v), ensure_ascii=False)  # a JSON string is a TOML basic string
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to the spec")


def to_toml(spec: dict) -> str:
    """The spec as TOML: scalars first, then one table per dict (one level, as the audit spec has). None is left out."""
    lines = [f"{k} = {_toml_value(v)}" for k, v in spec.items() if v is not None and not isinstance(v, dict)]
    for k, v in spec.items():
        if isinstance(v, dict):
            lines += ["", f"[{k}]"] + [f"{kk} = {_toml_value(vv)}" for kk, vv in v.items() if vv is not None]
    return "# written by synaptext.audit_api\n" + "\n".join(lines) + "\n"


def _held_out(held_out_unit, roles) -> str:
    if held_out_unit:
        return held_out_unit
    for r in ("trial", "sentence", "story", "session", "participant"):
        if r in roles:
            return r
    return "item"


# ----------------------------------------------------------------------------- running synaptext
def _python_path() -> str:
    """This interpreter's import path for the CLI's Python child: a fit_predict pickled by reference (a function of a
    module next to the notebook) must import the same way there."""
    seen, out = set(), []
    for p in [os.getcwd(), *sys.path, *os.environ.get("PYTHONPATH", "").split(os.pathsep)]:
        if p and p not in seen and os.path.isdir(p):
            seen.add(p)
            out.append(p)
    return os.pathsep.join(out)


def run_cli(spec_path, out, *, cli=None, python=None, gpus=(), verbose=False) -> dict:
    """Run `synaptext audit SPEC --json` and return its JSON document; raise AuditError when the audit could not run."""
    exe = find_cli(cli)
    cmd = _cmd(exe) + ["audit", str(spec_path), "--json", "--python", str(python or sys.executable), "--out", str(out)]
    for g in gpus:
        cmd += ["--gpu", str(int(g))]
    env = {**os.environ, "PYTHONPATH": _python_path()}
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                             env=env, stdin=subprocess.DEVNULL)
    except OSError as e:
        raise _error(f"could not start {exe}: {e}") from None
    stdout = []
    reader = threading.Thread(target=lambda: stdout.append(p.stdout.read()), daemon=True)
    reader.start()
    err = []
    for line in p.stderr:  # the CLI's messages and the audit's progress, live when verbose
        err.append(line)
        if verbose:
            sys.stderr.write(line)
            sys.stderr.flush()
    p.wait()
    reader.join()
    text = "".join(stdout)
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        tail = "".join(err[-20:])
        raise _error(f"`synaptext audit` exited {p.returncode} without a JSON document; its messages:\n{tail}") from None
    if not doc.get("ok"):
        tail = "".join(err[-20:])
        raise _error(f"{doc.get('error', 'the audit did not run')}\n(synaptext audit's messages:\n{tail})")
    return doc


def _cmd(exe: str) -> list:
    """`synaptext`, told to use this synaptext's checkout when it is one (the CLI then runs the synaptext imported here)."""
    return [exe, "--repo", str(REPO)] if (REPO / "pipeline" / "experiments.toml").is_file() else [exe]


def export_record(record_path, fmt: str = "latex", *, cli=None) -> dict:
    """An audit record for a paper: `synaptext audit --record RECORD --export FMT --json`'s "export" part (table, methods,
    bibtex, citation_source, text). Nothing runs but the formatting; no Python child."""
    if fmt not in ("latex", "markdown"):
        raise ValueError(f"fmt must be 'latex' or 'markdown', not {fmt!r}")
    exe = find_cli(cli)
    p = subprocess.run(_cmd(exe) + ["audit", "--record", str(record_path), "--export", fmt, "--json"],
                       capture_output=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    try:
        doc = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise _error(f"`synaptext audit --export` exited {p.returncode} without a JSON document:\n{p.stderr[-2000:]}") from None
    if not doc.get("ok"):
        raise _error(doc.get("error", "the export did not run"))
    return doc["export"]


def _result(doc: dict, inputs: Path, cli: str = "") -> AuditResult:
    return AuditResult(outcome=doc["verdict"], checks=[dict(c) for c in doc.get("checks") or []],
                       record_path=doc["record_path"], report=doc.get("report", ""), label=doc.get("label", ""),
                       run_id=doc.get("run_id", ""), metric=doc.get("metric", ""), value=doc.get("value"),
                       exit_code=doc.get("exit_code", 0), inputs_dir=str(inputs), document=doc, cli=cli)


# ----------------------------------------------------------------------------- model mode
def _dumps(fn) -> bytes:
    """fit_predict pickled; cloudpickle (or joblib's copy of it) pickles a notebook's function by value."""
    for mod in ("cloudpickle", "joblib.externals.cloudpickle"):
        try:
            return importlib.import_module(mod).dumps(fn)
        except ImportError:
            continue
    return pickle.dumps(fn)


ENTRY_STUB = '''# written by synaptext.audit_api: the fit_predict given to audit(), pickled next to this file
import pickle
from pathlib import Path

with open(Path(__file__).with_name("fit_predict.pkl"), "rb") as f:
    fit_predict = pickle.load(f)
'''


def _entry(fit_predict, inputs: Path) -> str:
    if isinstance(fit_predict, (str, os.PathLike)):  # "file.py:func" or "module:func", as in a spec
        mod, _, func = str(fit_predict).rpartition(":")
        if not mod or not func:
            raise _error(f"fit_predict {fit_predict!r}: expected a callable, 'file.py:function' or 'module:function'")
        return f"{Path(mod).resolve()}:{func}" if mod.endswith(".py") else str(fit_predict)
    if not callable(fit_predict):
        raise _error(f"fit_predict must be callable, not {type(fit_predict).__name__}")
    try:
        blob = _dumps(fit_predict)
    except Exception as e:
        raise _error(f"fit_predict cannot be pickled ({type(e).__name__}: {e}); put it in a file and pass "
                     "fit_predict='my_decoder.py:fit_predict'") from None
    (inputs / "fit_predict.pkl").write_bytes(blob)
    (inputs / "fit_predict.py").write_text(ENTRY_STUB)
    return f"{inputs / 'fit_predict.py'}:fit_predict"


def _array(v, name, n=None):
    a = np.asarray(v)
    if a.dtype == object:
        a = a.astype(str)  # the .npz is read with allow_pickle=False
    if n is not None and len(a) != n:
        raise _error(f"{name} has {len(a)} entries; X has {n} rows")
    return a


def audit(fit_predict=None, X=None, y=None, *, groups=None, trials=None, participants=None, sessions=None,
          held_out_unit=None, task="classification", metric="balanced_accuracy", folds=None, n_folds=5,
          fit_within=None, controls=None, peripheral=None, n_perm=1000, n_refit=100, seed=0, alpha=0.05,
          label=None, dataset=None, out=None, gpus=(), gpu_mem_mib=None, cli=None, python=None,
          verbose=False) -> AuditResult:
    """Audit fit_predict on (X, y) under the bench's controls: model mode of `synaptext audit` (docs/audit.md).

    fit_predict(X_train, y_train, X_test, *, seed) -> one prediction per test row (seed only if it takes it); a callable
    or "file.py:function" / "module:function" (e.g. "synaptext.audit_models:logreg").
    X: array (n, ...), y: n labels. Grouping: `groups` {role: n values}, or the shortcuts trials=, participants=,
    sessions=. held_out_unit: the role no fold may have on both sides (default: trial, sentence, story, session,
    participant, whichever is given first in that order; else "item").
    folds: your own fold label per row, audited as given and compared with folds grouped by the held-out unit; without
    it the audit makes the grouped folds (n_folds). fit_within: a role to fit within (subject-specific decoders).
    controls: a subset of ["noise", "zero", "peripheral_only"] (default: noise and zero, plus peripheral_only when
    `peripheral` names channel indices on axis 1). gpus: card indices fit_predict may use; each passes `synaptext run`'s
    GPU gates. Returns an AuditResult; raises AuditError when the audit cannot run (bad input, no `synaptext`).
    """
    if isinstance(fit_predict, Mapping):
        raise TypeError("audit(spec, out_root) is now run_spec(spec, out_root); audit() takes fit_predict, X, y")
    if X is None or y is None:
        raise TypeError("audit() needs fit_predict, X and y")
    X = np.asarray(X)
    n = len(X)
    y = _array(y, "y", n)
    roles = {**(groups or {})}
    for role, v in (("trial", trials), ("participant", participants), ("session", sessions)):
        if v is not None:
            roles[role] = v
    label = _label(label or getattr(fit_predict, "__name__", None) or str(fit_predict).rpartition(":")[2])
    out = Path(out).resolve() if out is not None else workspace()
    inputs = _inputs_dir(out, label)
    arrays = {"X": X, "y": y}
    for role, v in roles.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", role):
            raise _error(f"group role {role!r}: letters, digits and '_'")
        arrays[f"group_{role}"] = _array(v, role, n)
    if folds is not None:
        arrays["fold"] = _array(folds, "folds", n)
    np.savez(inputs / "data.npz", **arrays)
    gpus = list(gpus or [])
    model = {"entry": _entry(fit_predict, inputs), "data": str(inputs / "data.npz"), "n_folds": int(n_folds),
             "n_refit": int(n_refit), "user_folds": "fold" if folds is not None else None, "fit_within": fit_within,
             "peripheral": [int(c) for c in peripheral] if peripheral is not None else None,
             "controls": list(controls) if controls is not None else None, "gpus": len(gpus) or None,
             "gpu_mem_mib": gpu_mem_mib}
    spec = {"label": label, "task": task, "metric": metric, "held_out_unit": _held_out(held_out_unit, roles),
            "dataset": dataset, "alpha": float(alpha), "n_perm": int(n_perm), "seed": int(seed),
            "groups": {role: f"group_{role}" for role in roles}, "model": model}
    spec_path = inputs / "spec.toml"
    spec_path.write_text(to_toml(spec), encoding="utf-8")
    doc = run_cli(spec_path, out, cli=cli, python=python, gpus=gpus, verbose=verbose)
    return _result(doc, inputs, find_cli(cli))


# ----------------------------------------------------------------------------- file mode
def _columns(table) -> list:
    if hasattr(table, "columns"):
        return [str(c) for c in table.columns]
    if isinstance(table, Mapping):
        return [str(c) for c in table]
    if isinstance(table, (list, tuple)) and table and isinstance(table[0], Mapping):
        return [str(c) for c in table[0]]
    if isinstance(table, (str, os.PathLike)):
        from .audit import read_table
        rows = read_table(table)
        return list(rows[0]) if rows else []
    raise _error(f"a table must be a DataFrame, a path, a mapping of columns or a list of rows, not "
                 f"{type(table).__name__}")


def _write_table(table, path: Path) -> str:
    """The table as a file the CLI reads: a path is used where it is, anything else is written as CSV."""
    if isinstance(table, (str, os.PathLike)):
        return str(Path(table).resolve())
    if hasattr(table, "to_csv"):
        table.to_csv(path, index=False)
        return str(path)
    if isinstance(table, Mapping):
        cols = list(table)
        values = [list(np.asarray(table[c]).tolist()) for c in cols]
        if len({len(v) for v in values}) > 1:  # zip would stop at the shortest
            raise _error(f"{path.stem}: the columns differ in length: "
                         + ", ".join(f"{c} {len(v)}" for c, v in zip(cols, values)))
        rows = zip(*values)
    elif isinstance(table, (list, tuple)):
        cols = list(dict.fromkeys(k for r in table for k in r))
        rows = ([r.get(c, "") for c in cols] for r in table)
    else:
        raise _error(f"cannot write a {type(table).__name__} as a table")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    return str(path)


def audit_files(predictions=None, *, split=None, split_from_folds=False, controls=None, task="classification",
                metric="balanced_accuracy", held_out_unit=None, groups=None, columns=None, retrieval=None,
                decoding=None, aggregate=None, perm_within=None, perm_unit=None, per_group=None, distinct_warn=None,
                same_output_max=None, n_perm=1000, seed=0, alpha=0.05, label="predictions", dataset=None, out=None,
                no_text=False, cli=None, python=None, verbose=False) -> AuditResult:
    """Audit a decoder's predictions: file mode of `synaptext audit` (docs/audit.md). Nothing of the decoder runs.

    predictions: one row per test item with id, y_true, y_pred (retrieval: rank), optional fold and seed, and grouping
    columns; a pandas DataFrame, a path (CSV, TSV, JSON Lines), a mapping of columns or a list of row dicts.
    split: the same, with id, fold, role (train/test) and the grouping columns for every item of every fold; or
    split_from_folds=True to derive it from the predictions' fold column. Without either, the outcome is incomplete.
    controls: {name: table} of predictions under a control (noise, zero, shuffled_input, shuffled_train, lm_only,
    peripheral_only).
    Generated text (task="generation"): y_true and y_pred are text; metric wer, cer, bleu1..bleu4 or rouge1_f;
    decoding "autoregressive" or "teacher_forcing"; same_output_max (default 0.5): the largest share of items allowed
    to get the same text from an input control (noise, zero, shuffled_input) as from the real input.
    groups: {role: column}, or a list of columns that are their own role; default: the columns of the predictions named
    trial, participant, session, sentence or story. When only the split has the trial or the held-out unit, name it here:
    otherwise single rows are the unit. held_out_unit: as in audit(). columns: renames ({"y_pred": "pred"}).
    perm_within, perm_unit: what the nulls permute, and within what (docs/audit.md, "What is permuted").
    retrieval: {"candidates": K, "top_k": k}. aggregate: {"per_fold": True, "by": "participant"}.
    no_text=True writes a metrics-only record (`synaptext audit --no-text`): no group value or target text in it.
    """
    if isinstance(predictions, Mapping) and "task" in predictions and ("files" in predictions
                                                                      or "model" in predictions):
        raise TypeError("audit_files(spec) is now audit_spec_files(spec); audit_files() takes the predictions")
    if predictions is None:
        raise TypeError("audit_files() needs the predictions")
    cols = _columns(predictions)
    if groups is None:
        groups = {r: r for r in ROLES if r in cols}
    elif not isinstance(groups, Mapping):
        groups = {c: c for c in groups}
    label = _label(label)
    out = Path(out).resolve() if out is not None else workspace()
    inputs = _inputs_dir(out, label)
    files = {"predictions": _write_table(predictions, inputs / "predictions.csv")}
    if split is not None:
        files["split"] = _write_table(split, inputs / "split.csv")
    if split_from_folds:
        files["split_from_folds"] = True
    ctrl = {name: _write_table(t, inputs / f"control_{_label(name)}.csv") for name, t in (controls or {}).items()}
    spec = {"label": label, "task": task, "metric": metric, "held_out_unit": _held_out(held_out_unit, groups),
            "dataset": dataset, "decoding": decoding, "alpha": float(alpha), "n_perm": int(n_perm), "seed": int(seed),
            "distinct_warn": distinct_warn, "same_output_max": same_output_max, "perm_within": perm_within,
            "perm_unit": perm_unit, "per_group": per_group,
            "groups": dict(groups), "columns": dict(columns) if columns else None,
            "retrieval": dict(retrieval) if retrieval else None, "aggregate": dict(aggregate) if aggregate else None,
            "files": files, "controls": ctrl or None, "no_text": True if no_text else None}
    spec_path = inputs / "spec.toml"
    spec_path.write_text(to_toml(spec), encoding="utf-8")
    doc = run_cli(spec_path, out, cli=cli, python=python, verbose=verbose)
    return _result(doc, inputs, find_cli(cli))
