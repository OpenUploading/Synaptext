"""T7.3's done criterion: the audit of E1.2's own predictions against the E1.2 records, within tolerance.

    python examples/audit/e12/compare.py --files FILES_JSON --model MODEL_JSON --record NEW_RECORD [--reference REC]

FILES_JSON and MODEL_JSON are the `synaptext audit --json` documents of examples/audit/e12's files.toml and model.toml.
NEW_RECORD is the record of the run whose predictions were audited; REC (default: the committed E1.2 record) is the
published reference. Criteria, fixed before the run:
  (a) the file-mode score is within the tolerance of each record's obs;
  (b) the model-mode refit-null mean is within the tolerance of each record's null_mean, and the model-mode score
      within the tolerance of obs;
  (c) the pairing-null mean is reported (expected near 0.25; not comparable with the refit null).
Prints one JSON document (every number, per participant too) and a table; exit 0 when (a) and (b) hold, 1 otherwise.
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REFERENCE = REPO / "results" / "inner_speech_eeg" / "riemann_lr_h11" / "20261204T015032Z-h11.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--files", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--reference", type=Path, default=REFERENCE)
    ap.add_argument("--condition", default="inner")
    ap.add_argument("--setting", default="trial_cv_C1")
    ap.add_argument("--tolerance", type=float, default=0.5, help="points; pipeline/experiments.toml E1.2")
    a = ap.parse_args()
    fdoc, mdoc = json.loads(a.files.read_text()), json.loads(a.model.read_text())
    for name, d in (("files", fdoc), ("model", mdoc)):
        if not d.get("ok"):
            raise SystemExit(f"the {name} audit did not run: {d.get('error')}")
    frec, mrec = json.loads(Path(fdoc["record_path"]).read_text()), json.loads(Path(mdoc["record_path"]).read_text())
    refit = mrec["model"]["refit_null"]
    records = {"new": json.loads(a.record.read_text()), "reference": json.loads(a.reference.read_text())}

    criteria = []

    def check(cid, what, got, want):
        diff = 100 * (got - want)
        criteria.append({"criterion": cid, "what": what, "audit": got, "record": want, "diff_points": round(diff, 4),
                         "within_tolerance": abs(diff) <= a.tolerance})

    for label, r in records.items():
        s = r["summary"][a.condition][a.setting]
        rid = r["run_id"]
        check("a", f"file-mode score vs {label} record {rid} obs", frec["summary"]["real"]["value"], s["obs"])
        check("b", f"model-mode refit-null mean vs {label} record {rid} null_mean", refit["mean"], s["null_mean"])
        check("b", f"model-mode score vs {label} record {rid} obs", mrec["summary"]["real"]["value"], s["obs"])

    per_participant = {}
    for p, g in sorted(frec["per_group"].items()):
        n = str(int(p.split("-")[1]))
        row = {"audit_files_value": g["value"], "audit_model_value": mrec["per_group"][p]["value"],
               "audit_refit_null_mean": refit["per_group"][p]["mean"], "audit_pairing_null_mean": g["null_mean"]}
        for label, r in records.items():
            s = r["per_subject"][a.condition][n][a.setting]
            row[f"{label}_obs"], row[f"{label}_null_mean"] = s["obs"], s["null_mean"]
        per_participant[p] = row

    ok = all(c["within_tolerance"] for c in criteria)
    out = {
        "issue": 180, "ok": ok, "tolerance_points": a.tolerance, "condition": a.condition, "setting": a.setting,
        "criteria": criteria,
        "c_pairing_null": {"mean": frec["summary"]["null"]["mean"], "n_perm": frec["summary"]["null"]["n_perm"],
                           "within": frec["summary"]["null"]["within"], "nominal_chance": frec["chance"].get("nominal")},
        "refit_null": {k: refit[k] for k in ("mean", "sd", "q05", "q95", "p", "n_perm", "within")},
        "aggregate": frec["aggregate"]["description"],
        "audits": {name: {"verdict": rec["verdict"], "record_path": d["record_path"], "bench_commit": rec["bench_commit"],
                          "checks": {c["id"]: c["status"] for c in rec["checks"]}}
                   for name, rec, d in (("files", frec, fdoc), ("model", mrec, mdoc))},
        "model": {k: mrec["model"][k] for k in ("folds", "n_folds", "fit_within", "fits", "wall_secs")},
        "records": {label: {"run_id": r["run_id"], "bench_commit": r["bench_commit"], "host": r["host"],
                            "environment": r.get("environment")} for label, r in records.items()},
        "per_participant": per_participant,
    }
    print(json.dumps(out, indent=1))
    print(f"\nT7.3 validation on E1.2 {a.condition}/{a.setting} (tolerance {a.tolerance} points):")
    for c in criteria:
        print(f"  ({c['criterion']}) {'PASS' if c['within_tolerance'] else 'FAIL'}  {c['what']}: "
              f"audit {c['audit']:.4f}, record {c['record']:.4f} ({c['diff_points']:+.2f} points)")
    print(f"  (c) pairing null mean {out['c_pairing_null']['mean']:.4f} (nominal chance "
          f"{out['c_pairing_null']['nominal_chance']}); refit null mean {refit['mean']:.4f}")
    print(f"  overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
