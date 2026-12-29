"""examples/audit/e12/compare.py on synthetic records: the last step of examples/audit/e12/run.sh."""
import importlib.util
import json
from pathlib import Path

import pytest

COMPARE = Path(__file__).resolve().parents[1] / "examples" / "audit" / "e12" / "compare.py"


@pytest.fixture
def compare(tmp_path, monkeypatch, capsys):
    """compare.main on a run whose score is `obs`: (exit code, its JSON document)."""
    spec = importlib.util.spec_from_file_location("e12_compare", COMPARE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def write(name, doc):
        (tmp_path / name).write_text(json.dumps(doc))
        return str(tmp_path / name)

    def run(obs):
        cell = {"trial_cv_C1": {"obs": 0.30, "null_mean": 0.25}}
        record = {"run_id": "r1", "bench_commit": "c1", "environment": {"python": "3.10"}, "summary": {"inner": cell},
                  "per_subject": {"inner": {"1": cell}}}  # as records.py writes them: no `host`
        audit = {"verdict": "flagged", "bench_commit": "c2", "checks": [{"id": "permutation_null", "status": "fail"}],
                 "summary": {"real": {"value": obs}, "null": {"mean": 0.25, "n_perm": 99, "within": "session"}},
                 "per_group": {"sub-01": {"value": obs, "null_mean": 0.25}}, "chance": {"nominal": 0.25},
                 "aggregate": {"description": "pooled"}}
        refit = {"mean": 0.251, "sd": 0.01, "q05": 0.23, "q95": 0.27, "p": 0.2, "n_perm": 20, "within": "session",
                 "per_group": {"sub-01": {"mean": 0.251}}}
        model = {"refit_null": refit, "folds": "5-fold", "n_folds": 5, "fit_within": None, "fits": 105, "wall_secs": 1.0}
        argv = ["compare.py", "--record", write("new.json", record), "--reference", write("reference.json", record)]
        for name, rec in (("files", audit), ("model", {**audit, "model": model})):
            argv += [f"--{name}", write(f"{name}.json", {"ok": True, "record_path": write(f"{name}-record.json", rec)})]
        monkeypatch.setattr("sys.argv", argv)
        code = mod.main()
        return code, json.JSONDecoder().raw_decode(capsys.readouterr().out)[0]
    return run


def test_records_without_a_host_are_compared(compare):
    """Records name no machine, and compare.py ended in KeyError: 'host' after the whole run."""
    code, doc = compare(0.302)
    assert code == 0 and doc["ok"] and len(doc["criteria"]) == 6
    assert doc["records"]["new"] == {"run_id": "r1", "bench_commit": "c1", "environment": {"python": "3.10"}}
    assert doc["per_participant"]["sub-01"]["new_obs"] == 0.30


def test_a_score_outside_the_tolerance_exits_one(compare):
    code, doc = compare(0.31)
    assert code == 1 and [c["within_tolerance"] for c in doc["criteria"]] == [False, True, False] * 2
