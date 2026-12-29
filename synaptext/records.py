"""Run summaries: results/<family>/<method>/<run_id>.json, written by run scripts only (docs/protocol.md §4)."""
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

from .paths import REPO, results_root, runs_root


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _checkout_commit():
    """Commit of the checkout now; a tree without .git (an Azure ML job's `git archive`) has COMMIT instead."""
    c = _git("rev-parse", "--short", "HEAD")
    if c:
        return c + ("-dirty" if _git("status", "--porcelain") else "")
    f = REPO / "COMMIT"
    return f.read_text().strip() if f.exists() else "unknown"


# Read once, when the run imports this module (runners import it at the top): a tree without .git may be
# copied over again while a long run goes on, and the record must name the code that ran, not the tree at write time.
_START_COMMIT = _checkout_commit()


def _job_commit():
    """Launch commit of the bench job this process belongs to: "commit" in $SYNAPTEXT_RUNS/_jobs/$SYNAPTEXT_JOB_ID/job.json,
    which `synaptext run` writes before it starts the run. None outside bench, or if job.json cannot be read."""
    job = os.environ.get("SYNAPTEXT_JOB_ID")
    if not job:
        return None
    try:
        c = json.loads((runs_root() / "_jobs" / job / "job.json").read_text()).get("commit")
    except (OSError, ValueError, AttributeError, RuntimeError):
        return None
    return c.strip() if isinstance(c, str) and c.strip() else None


def bench_commit():
    """The commit a run started from: under `synaptext run`, the job's launch commit (job.json); otherwise the
    checkout's commit when this module was first imported. A re-sync of the tree during the run changes neither."""
    return _job_commit() or _START_COMMIT


LIBS = ("numpy", "scipy", "scikit-learn", "mne", "pyriemann", "torch", "transformers")


def visible_gpu_names() -> list[str]:
    """The models of the cards in CUDA_VISIBLE_DEVICES (by index), each once, from nvidia-smi; empty for a CPU run,
    without nvidia-smi, or when the variable names cards by UUID. `synaptext measure` matches its run-time estimate on
    the model (crates/bench-cli/src/measure/estimate.rs)."""
    want = {s.strip() for s in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if s.strip()}
    if not want:
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    names: list[str] = []
    for line in out.splitlines():
        index, _, name = line.partition(",")
        if index.strip() in want and name.strip() and name.strip() not in names:
            names.append(name.strip())
    return names


def environment() -> dict:
    """Platform and library versions: cross-machine numerical differences are diagnosed from these. With a card,
    its model too (`gpu_name`; `gpu_names` when the visible cards are of several models)."""
    env = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine()}
    for lib in LIBS:
        try:
            env[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            pass
    names = visible_gpu_names()
    if len(names) == 1:
        env["gpu_name"] = names[0]
    elif names:
        env["gpu_names"] = names
    return env


def new_run_id(tag: str) -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + tag


def write_record(family: str, method: str, run_id: str, payload: dict, root: Path | None = None) -> Path:
    rec = {
        "family": family,
        "method": method,
        "run_id": run_id,
        "bench_commit": bench_commit(),
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": environment(),
        **payload,
    }
    out = (root or results_root()) / family / method / f"{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")  # whatever the locale
    return out


# ----------------------------------------------------------------------------- dev records (docs/design/dev-layer.md 3.8, 3.11)
DEV_RECORD = "record.json"
DEV_UNITS = "units.jsonl.gz"
MAX_DEPTH = 64  # the contract's nesting bound (docs/design/dev-layer.md 3.11, amendment 4 addendum)


class DevRecordError(ValueError):
    """A dev record or sidecar the contract forbids: nothing is written (the run fails; no invalid record exists)."""


def _under_results(path: Path) -> bool:
    res = (REPO / "results").resolve()
    p = Path(path).resolve()
    return p == res or res in p.parents


def _depth(x, d=1) -> int:
    if isinstance(x, dict):
        return max([d] + [_depth(v, d + 1) for v in x.values()])
    if isinstance(x, list):
        return max([d] + [_depth(v, d + 1) for v in x])
    return d


def _finite(x, path="record") -> None:
    """Every number is finite and fits a float (no NaN, no Infinity, no integer too large for a float)."""
    import math
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return
    if isinstance(x, (int, float)):
        try:
            ok = math.isfinite(float(x))
        except OverflowError:
            ok = False
        if not ok:
            raise DevRecordError(f"{path} is not a finite number: {x!r}")
        return
    if isinstance(x, dict):
        for k, v in x.items():
            _finite(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            _finite(v, f"{path}[{i}]")


def dev_summary(decls: dict, rows: list[dict], seeds: list[int]) -> dict:
    """summary[cell][metric] = {"seeds": {"<seed>": v}, "mean", "seed_sd"}, computed from the sidecar rows with
    synaptext/unit_stats.py, so the record and its sidecar agree by construction. Every seed must have every cell, and every
    value must be defined (a ratio whose denominators sum to 0 is refused)."""
    from . import unit_stats as U
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["cell"], r["seed"]), []).append(r["scores"])
    cells = sorted({c for c, _ in groups})
    out: dict = {}
    for cell in cells:
        out[cell] = {}
        for name, decl in decls.items():
            vals = {}
            for s in seeds:
                stats = groups.get((cell, s))
                if not stats:
                    raise DevRecordError(f"cell {cell} has no rows for seed {s} (seeds {seeds})")
                try:
                    vals[str(s)] = U.value(decl, [sc[name] for sc in stats])
                except (U.StatsError, KeyError) as e:
                    raise DevRecordError(f"{cell} / {name} / seed {s}: {e}") from None
            xs = list(vals.values())
            mean = sum(xs) / len(xs)
            sd = (sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else None
            out[cell][name] = {"seeds": vals, "mean": mean, "seed_sd": sd}
    return out


def plugin_provenance(names, registry=None):
    """[{name, kind, source, dist, version, sha256}] of each named plugin contribution, from the registry
    (synaptext/plugins/registry.py: built in, entry points, the project's and the workspace's TOML registries)."""
    from .plugins import registry as R
    if isinstance(names, str) or not all(isinstance(n, str) for n in names):
        raise DevRecordError(f"plugins must be a list of contribution names, got {names!r}"[:300])
    reg = registry or R.discover(REPO, workspace=_workspace(), project=Path.cwd())
    try:
        return R.provenance(list(dict.fromkeys(names)), reg)
    except KeyError as e:
        raise DevRecordError(str(e.args[0])) from None


def _workspace():
    from .paths import workspace_root
    try:
        return workspace_root()
    except Exception:  # noqa: BLE001 - no workspace: only the built-in and installed plugins
        return None


def write_dev_record(eval_dir: Path, record: dict, rows: list[dict], decls: dict,
                     index: Path | None = None, nulls: dict | None = None, plugins=None) -> Path:
    """Writes a dev evaluation dir: <eval_dir>/units.jsonl.gz (the sidecar) and <eval_dir>/record.json.

    The writer's side of the comparison contract (docs/design/dev-layer.md 3.11):
    - never under the checkout's results/ (a dev record is not a measurement record);
    - every sidecar row is an object with string id, participant and cell, an integer seed, and per declared metric
      statistics that pass unit_stats.check_unit (finite, at most 2^53, whole-number counts, m_k <= c_k <= hyp_len);
      no two rows share a (cell, seed, unit), and a unit has one participant;
    - every declaration has a known agg and a boolean higher_is_better;
    - the summary is computed here from the rows (dev_summary); every seed has every cell, every value is defined;
    - record.json is an object nested at most 64 levels deep, every number in it is finite, and it holds no lone
      surrogate (it is written as strict UTF-8 JSON).
    `guards` must be {"ok": bool, "failed": [names], "checks": {...}} with ok == (failed == []).
    `nulls`, optional: {cell: {metric: null block}}, each arm's own null on a summarised cell and metric (LibriBrain's
    circular shift); it goes to summary[cell][metric]["null"], where `synaptext compare` shows it.
    `plugins`, optional: the full names of the plugin contributions the run used (`synaptext plugins list`, e.g.
    "mylab:acc_k.mylab@1"); each goes to `plugins` with its provenance (kind, source, distribution, version, sha256 of
    its files), beside the fork HEAD and tree the record keeps. An unknown name is an error. Any failure raises
    DevRecordError and writes nothing. The sidecar is written without a time stamp, rows sorted, so equal rows give
    equal bytes. One line goes to `index` ($SYNAPTEXT_RUNS/_dev/index.jsonl by default).
    """
    import gzip
    import hashlib
    import io
    from . import unit_stats as U
    eval_dir = Path(eval_dir)
    if _under_results(eval_dir):
        raise DevRecordError(f"{eval_dir} is under results/: dev records never go there (docs/design/dev-layer.md section 4)")
    for name, decl in decls.items():
        try:
            U.stats_len(decl)
        except U.StatsError as e:
            raise DevRecordError(f"units.metrics[{name!r}]: {e}") from None
        if not isinstance(decl.get("higher_is_better"), bool):
            raise DevRecordError(f"units.metrics[{name!r}] has no boolean higher_is_better")
    seen, who = set(), {}
    for r in rows:
        if not isinstance(r, dict) or any(k not in r for k in ("id", "participant", "seed", "cell", "scores")):
            raise DevRecordError(f"a sidecar row is not an object with id, participant, seed, cell and scores: {r!r}"[:300])
        if not all(isinstance(r[k], str) for k in ("id", "participant", "cell")):
            raise DevRecordError(f"a sidecar row's id, participant and cell must be strings: {r!r}"[:300])
        if isinstance(r["seed"], bool) or not isinstance(r["seed"], int):
            raise DevRecordError(f"unit {r['id']} has seed {r['seed']!r}, not an integer")
        key = (r["cell"], r["seed"], r["id"])
        if key in seen:
            raise DevRecordError(f"two sidecar rows for cell {key[0]}, seed {key[1]}, unit {key[2]}")
        seen.add(key)
        if who.setdefault(r["id"], r["participant"]) != r["participant"]:
            raise DevRecordError(f"unit {r['id']} has two participants")
        for name, decl in decls.items():
            try:
                U.check_unit(decl, r["scores"].get(name) if isinstance(r["scores"], dict) else None)
            except U.StatsError as e:
                raise DevRecordError(f"unit {r['id']} (cell {r['cell']}, seed {r['seed']}) {name}: {e}") from None
    seeds = record.get("seeds")
    if not (isinstance(seeds, list) and seeds and all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)):
        raise DevRecordError(f"seeds must be a non-empty list of integers, got {seeds!r}")
    if sorted({k[1] for k in seen}) != sorted(seeds):
        raise DevRecordError(f"the rows' seeds {sorted({k[1] for k in seen})} are not the record's {sorted(seeds)}")
    g = record.get("guards")
    if not (isinstance(g, dict) and isinstance(g.get("ok"), bool) and isinstance(g.get("failed"), list)
            and all(isinstance(x, str) for x in g["failed"]) and g["ok"] == (g["failed"] == [])):
        raise DevRecordError(f"guards must be {{ok: bool, failed: [names], checks}} with ok == (failed == []): {g!r}")
    lines = [json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
             for r in sorted(rows, key=lambda r: (r["cell"], r["seed"], r["id"]))]
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        for line in lines:
            gz.write(line.encode("utf-8"))
    sidecar = buf.getvalue()
    rec = dict(record)
    rec["summary"] = dev_summary(decls, rows, seeds)
    for cell, by_metric in (nulls or {}).items():
        for name, block in by_metric.items():
            if name not in rec["summary"].get(cell, {}):
                raise DevRecordError(f"a null for {cell} / {name}, which the summary does not have")
            if not isinstance(block, dict):
                raise DevRecordError(f"the null for {cell} / {name} is not an object")
            rec["summary"][cell][name]["null"] = block
    if plugins:
        rec["plugins"] = plugin_provenance(plugins)
    rec["units"] = {"path": DEV_UNITS, "sha256": hashlib.sha256(sidecar).hexdigest(), "n": len(rows),
                    "metrics": decls}
    rec.setdefault("kind", "dev")
    rec.setdefault("comparison", [])
    if rec["kind"] != "dev" or rec["comparison"] != []:
        raise DevRecordError("a dev record has kind \"dev\" and an empty comparison")
    rec.setdefault("bench_commit", bench_commit())
    rec.setdefault("written_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    rec.setdefault("environment", environment())
    if _depth(rec) > MAX_DEPTH:
        raise DevRecordError(f"record.json would nest more than {MAX_DEPTH} levels")
    _finite(rec)
    try:
        text = (json.dumps(rec, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    except (ValueError, UnicodeEncodeError) as e:  # a non-finite number or a lone surrogate
        raise DevRecordError(f"record.json cannot be written as strict UTF-8 JSON: {e}") from None
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / (DEV_UNITS + ".tmp")).write_bytes(sidecar)
    (eval_dir / (DEV_UNITS + ".tmp")).replace(eval_dir / DEV_UNITS)
    (eval_dir / (DEV_RECORD + ".tmp")).write_bytes(text)
    (eval_dir / (DEV_RECORD + ".tmp")).replace(eval_dir / DEV_RECORD)
    idx = index if index is not None else runs_root() / "_dev" / "index.jsonl"
    idx.parent.mkdir(parents=True, exist_ok=True)
    with open(idx, "a", encoding="utf-8") as f:
        f.write(json.dumps({"written_utc": rec["written_utc"], "path": str(eval_dir.resolve()),
                            "kind": rec.get("lineage", {}).get("kind"), "config": rec.get("config"),
                            "run_id": rec.get("run_id"), "split": rec.get("split")}) + "\n")
    return eval_dir / DEV_RECORD
