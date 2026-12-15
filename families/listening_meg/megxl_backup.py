"""Back up E4.3's epoch checkpoints, and continue a seed from the backup when its own copy is damaged.

E4.3 (MEG-XL, run_megxl.py) continues each seed from upstream's checkpoint_latest.pt. A job that is cancelled, or cut
by its time limit, while it copies a new checkpoint to its state folder can leave that copy cut off. run_megxl
--resume-only then stops the seed instead of restarting it from epoch 0, but the seed cannot continue. Two commands
guard against that.

backup   Copies each unfinished seed's resume files from a run directory (for example the read-only mount of the
         state of the job that is training) into <dest>/<UTC stamp>/<seed dir>/. The resume files are
         checkpoint_latest.pt and the best-epoch files upstream keeps with it. The source is only read. Each seed is
         first copied to a staging folder on local disk, keeping the source's mtimes, and checked there; a copy that
         passes is written to <dest> in upstream's write order (checkpoint_latest.pt last), each file under a
         temporary name then renamed, and checked again where it was written, as `restore` will read it.

         Upstream writes, in an epoch that improves validation, checkpoint_best.pt, then the best-epoch npz files,
         then checkpoint_latest.pt; a state sync copies them in the same order. The backup reads them in the reverse
         order, newest first, so a copy that overlaps a sync takes an older checkpoint_latest.pt together with newer
         best-epoch files. The check below then catches it:
           - run_megxl's resume_plan, as run_megxl --plan applies it: checkpoint_latest.pt loads on CPU in the MEG-XL
             env, and no best-epoch file is newer than it;
           - checkpoint_best.pt loads, and holds the best epoch checkpoint_latest.pt names (best_val_epoch);
           - every best-epoch npz file loads with numpy;
           - no source file changed size or mtime while it was copied.
         A seed whose copy fails either check is copied again after --retry-s seconds (by then the next state sync
         of the job that is training has ended), up to --tries times.

         <dest>/<stamp>/verified.done is written last: JSON naming each seed that passed, with its epoch and files.
         scripts/azure/entry.sh copies *.done files to the state after everything else, so the marker is never
         there before the files it names.

restore  For each unfinished seed of run --resume under $SYNAPTEXT_RUNS, the seed's own files are checked the same way.
         If they would not continue, or continue from an earlier epoch than the newest verified backup of that seed,
         they are replaced by that backup's:
           - the backup is checked where it is, copied next to the seed directory in upstream's write order, checked
             again, then moved in (checkpoint_latest.pt last and newest);
           - a resume file the backup does not have is removed, so no file of a later epoch is left beside an
             earlier checkpoint.
         Each replacement is printed ("pct1_seed43: restored from backup <stamp> (epoch k of 50 done, ...): <why>")
         and appended to the seed's attempts.jsonl, which the run record keeps. A seed with no usable backup is left
         as it is, for run_megxl --plan to judge.
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from synaptext.paths import runs_root
from families.listening_meg import run_megxl as rx

VERIFIED = "verified.done"
WRITE_ORDER = ("checkpoint_best.pt", *(f for f in rx.BEST_FILES if f != "checkpoint_best.pt"), rx.LATEST)
STAMP_FMT = "%Y%m%dT%H%M%SZ"

PROBE_BEST = r"""
import json, sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(json.dumps({"epoch": int(c["epoch"]), "best_val_epoch": int(c.get("best_val_epoch", 0))}))
"""


def probe_best(path: Path) -> dict | None:
    """Load checkpoint_best.pt in the MEG-XL env, on CPU with no card visible: its epoch and best_val_epoch, or None
    if it does not load."""
    r = subprocess.run([str(rx.xl_python()), "-I", "-c", PROBE_BEST, str(path)], capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if r.returncode != 0:
        print(f"probe of {path} failed: {r.stderr.strip()[-500:]}", flush=True)
        return None
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def npz_loads(path: Path) -> bool:
    """Every array of an npz file reads back (the zip's checksums hold)."""
    try:
        with np.load(path, allow_pickle=True) as z:
            for k in z.files:
                z[k]
        return True
    except Exception as e:  # noqa: BLE001 - any failure to read is a damaged file
        print(f"{path} does not load: {type(e).__name__}: {e}", flush=True)
        return False


def check(d: Path, seed: int, pct: float, ckpt_name: str, probe=None, probe_b=None) -> dict:
    """Whether the resume files in seed directory d would continue: {"ok", "epoch" (epochs done), "reason"}."""
    plan = rx.resume_plan(d, seed, pct, ckpt_name, probe=probe)
    if plan["mode"] != "resume":
        return {"ok": False, "epoch": None, "reason": plan["reason"]}
    b = (probe_b or probe_best)(d / "checkpoint_best.pt")
    if not b:
        return {"ok": False, "epoch": None, "reason": "checkpoint_best.pt does not load"}
    if b.get("best_val_epoch") != plan.get("best_val_epoch"):
        return {"ok": False, "epoch": None,
                "reason": f"checkpoint_best.pt is the best of epoch {b.get('best_val_epoch')}, but {rx.LATEST} "
                          f"names epoch {plan.get('best_val_epoch')}"}
    bad = [f for f in rx.BEST_FILES if f.endswith(".npz") and (d / f).is_file() and not npz_loads(d / f)]
    if bad:
        return {"ok": False, "epoch": None, "reason": f"does not load: {', '.join(bad)}"}
    return {"ok": True, "epoch": int(plan["next_epoch"]), "reason": plan["reason"]}


def copy_atomic(src: Path, dst: Path, keep_mtime: bool) -> None:
    """Copy src to dst under a temporary name in dst's directory, fsync, rename: a reader of dst sees the old file
    (or none) or the whole new one. keep_mtime: give dst src's mtime (local disk only; a blob mount keeps the time
    it was written)."""
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        with open(src, "rb") as a, open(tmp, "wb") as b:
            shutil.copyfileobj(a, b, 16 * 2 ** 20)
            b.flush()
            os.fsync(b.fileno())
        if keep_mtime:
            st = src.stat()
            os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _sig(d: Path, names) -> dict:
    return {n: (st.st_size, st.st_mtime_ns) for n in names if (d / n).is_file() for st in [(d / n).stat()]}


def _gib(d: Path, names) -> float:
    return sum((d / n).stat().st_size for n in names if (d / n).is_file()) / 2 ** 30


def _seeds(run_dir: Path, seeds: list[int], pcts: list[float]):
    """(seed directory name, seed, pct, status) for every seed of the run."""
    for pct in pcts:
        for s in seeds:
            name = rx.seed_key(pct, s)
            yield name, s, pct, rx.seed_status(run_dir / name)


def backup(run_dir: Path, dest: Path, stage: Path, seeds: list[int], pcts: list[float], ckpt_name: str,
           tries: int = 4, retry_s: float = 960, stamp: str | None = None, probe=None, probe_b=None,
           sleep=time.sleep) -> dict:
    """Back up every unfinished seed of run_dir into dest/<stamp>/, through stage/<stamp>/ on local disk (module
    docstring). Returns the verified.done content; "failed" lists the seeds no copy of which passed the checks."""
    if not run_dir.is_dir():
        raise SystemExit(f"no run directory {run_dir}")
    stamp = stamp or time.strftime(STAMP_FMT, time.gmtime())
    out, scratch = dest / stamp, stage / stamp
    if (out / VERIFIED).exists():
        raise SystemExit(f"{out} is a finished backup: choose another stamp")
    todo = {}
    for name, s, pct, status in _seeds(run_dir, seeds, pcts):
        if status == "train":
            todo[name] = (s, pct)
        else:
            print(f"{name}: {status} (upstream finished), nothing to back up", flush=True)
    got = {}
    for k in range(1, tries + 1):
        for name, (s, pct) in list(todo.items()):
            src, tmp, dst = run_dir / name, scratch / name, out / name
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            names = [f for f in reversed(WRITE_ORDER) if (src / f).is_file()]
            before = _sig(src, names)
            for f in names:  # newest first: see the module docstring
                copy_atomic(src / f, tmp / f, keep_mtime=True)
            c = check(tmp, s, pct, ckpt_name, probe, probe_b)
            if c["ok"] and _sig(src, names) != before:
                c = {"ok": False, "reason": "the source changed while it was copied"}
            if c["ok"]:
                dst.mkdir(parents=True, exist_ok=True)
                for f in WRITE_ORDER:
                    if f not in names and (dst / f).exists():
                        (dst / f).unlink()
                for f in WRITE_ORDER:  # upstream's order: checkpoint_latest.pt last
                    if f in names:
                        copy_atomic(tmp / f, dst / f, keep_mtime=False)
                c2 = check(dst, s, pct, ckpt_name, probe, probe_b)
                if not c2["ok"]:
                    c = {"ok": False, "reason": f"the copy in {dst} does not pass: {c2['reason']}"}
            if c["ok"]:
                got[name] = {"seed": s, "train_pct": pct, "epoch": c["epoch"], "plan": c["reason"], "copy": k,
                             "files": {f: (dst / f).stat().st_size for f in names}}
                print(f"{name}: backed up, {c['reason']} ({_gib(dst, names):.2f} GiB, copy {k}): {dst}", flush=True)
                del todo[name]
            else:
                again = f"; copying again in {retry_s:.0f} s" if k < tries else ""
                print(f"{name}: copy {k} of {tries} would not continue ({c['reason']}){again}", flush=True)
        if not todo:
            break
        if k < tries:
            sleep(retry_s)
    if scratch.exists():
        shutil.rmtree(scratch)
    out.mkdir(parents=True, exist_ok=True)
    done = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stamp": stamp, "source": str(run_dir),
            "checkpoint": ckpt_name, "seeds": got, "failed": sorted(todo)}
    rx.write_atomic(out / VERIFIED, json.dumps(done, indent=1))
    return done


def verified_backups(backups: Path) -> list[tuple[str, dict]]:
    """(stamp, verified.done content) of every finished backup under backups, newest first."""
    rows = []
    for d in sorted(backups.iterdir() if backups.is_dir() else [], reverse=True):
        v = rx._read_json(d / VERIFIED)
        if isinstance(v, dict) and isinstance(v.get("seeds"), dict):
            rows.append((d.name, v))
    return rows


def restore(run_dir: Path, backups: Path, seeds: list[int], pcts: list[float], ckpt_name: str, probe=None,
            probe_b=None) -> dict:
    """Replace the resume files of each unfinished seed of run_dir that would not continue, or would continue from an
    earlier epoch than the newest usable backup, by that backup's (module docstring). Returns {seed dir: what was
    done}."""
    if not run_dir.is_dir():
        raise SystemExit(f"no run directory {run_dir}")
    found = verified_backups(backups)
    print(f"backups in {backups}: {', '.join(s for s, _ in found) or 'none verified'}", flush=True)
    result = {}
    for name, s, pct, status in _seeds(run_dir, seeds, pcts):
        out = run_dir / name
        if status != "train":
            result[name] = {"action": "none", "why": f"{status} (upstream finished)"}
            continue
        own = check(out, s, pct, ckpt_name, probe, probe_b)
        use = None
        for stamp, v in found:
            if name not in v["seeds"]:
                continue
            b = check(backups / stamp / name, s, pct, ckpt_name, probe, probe_b)
            if b["ok"]:
                use = (stamp, b)
                break
            print(f"{name}: backup {stamp} no longer passes ({b['reason']}); trying an older one", flush=True)
        if own["ok"] and (use is None or own["epoch"] >= use[1]["epoch"]):
            result[name] = {"action": "kept", "why": own["reason"]}
            print(f"{name}: own files kept ({own['reason']})" + (f"; newest backup {use[0]}: {use[1]['reason']}"
                                                                    if use else ""), flush=True)
            continue
        why = own["reason"] if not own["ok"] else (f"own files continue from epoch {own['epoch']}, the backup from "
                                                   f"epoch {use[1]['epoch']}")
        if use is None:
            result[name] = {"action": "none", "why": f"{why}; no usable backup"}
            print(f"{name}: own files would not continue ({why}) and no backup can replace them", flush=True)
            continue
        stamp, b = use
        _replace(out, backups / stamp / name, s, pct, ckpt_name, probe, probe_b)
        rx.log_attempt(out, {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": "restored",
                             "backup": stamp, "next_epoch": b["epoch"], "reason": why})
        result[name] = {"action": "restored", "backup": stamp, "epoch": b["epoch"], "why": why}
        print(f"{name}: restored from backup {stamp} ({b['reason']}): {why}", flush=True)
    return result


def _replace(out: Path, src: Path, seed: int, pct: float, ckpt_name: str, probe, probe_b) -> None:
    """Swap the resume files of out for those of backup seed directory src, through a checked staging copy."""
    stage = out.parent / f".restore-{out.name}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    names = [f for f in WRITE_ORDER if (src / f).is_file()]
    for f in names:  # upstream's write order: checkpoint_latest.pt last, hence newest
        shutil.copyfile(src / f, stage / f)
    c = check(stage, seed, pct, ckpt_name, probe, probe_b)
    if not c["ok"]:
        shutil.rmtree(stage)
        raise SystemExit(f"{out.name}: the copy of {src} does not pass ({c['reason']}); the seed's files are unchanged")
    out.mkdir(parents=True, exist_ok=True)
    for f in WRITE_ORDER:
        if f not in names and (out / f).exists():
            (out / f).unlink()
    for f in names:
        os.replace(stage / f, out / f)
    t = max((out / f).stat().st_mtime_ns for f in names)
    os.utime(out / rx.LATEST, ns=(t + 1, t + 1))   # newest, also on a file system with coarse timestamps
    shutil.rmtree(stage)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backup", help="copy and check each unfinished seed's resume files")
    r = sub.add_parser("restore", help="replace a seed's damaged or older resume files by a backup's")
    for p in (b, r):
        p.add_argument("--seeds", default=",".join(map(str, rx.SEEDS)))
        p.add_argument("--train-pct", default="1.0")
        p.add_argument("--checkpoint", choices=["meg-xl-med", "meg-xl-med-v2"], default="meg-xl-med")
        p.add_argument("--json", action="store_true", help="print the result as JSON at the end")
    b.add_argument("--run-dir", required=True, type=Path, help="the run directory to back up (only read)")
    b.add_argument("--dest", required=True, type=Path, help="the backups folder: the copy goes to <dest>/<stamp>/")
    b.add_argument("--stage", required=True, type=Path, help="a folder on local disk for the first copy and check")
    b.add_argument("--tries", type=int, default=4)
    b.add_argument("--retry-s", type=float, default=960, help="wait before copying a seed again (default: one state "
                                                               "sync of 900 s, and a minute)")
    r.add_argument("--resume", required=True, help="run_id of the run under $SYNAPTEXT_RUNS")
    r.add_argument("--backups", required=True, type=Path, help="the backups folder (only read)")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    pcts = [float(x) for x in args.train_pct.split(",")]
    ckpt = f"{args.checkpoint}.ckpt"
    if args.cmd == "backup":
        res = backup(args.run_dir, args.dest, args.stage, seeds, pcts, ckpt, tries=args.tries, retry_s=args.retry_s)
        rc = 1 if res["failed"] else 0
    else:
        res = restore(runs_root() / rx.FAMILY / rx.METHOD / args.resume, args.backups, seeds, pcts, ckpt)
        rc = 0
    if args.json:
        print(json.dumps(res, indent=1))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
