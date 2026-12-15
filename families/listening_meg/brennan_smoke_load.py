"""E4.6 smoke checks on the real files: the stages of pipeline/pipelines/brennan_smoke.toml, which azure_brennan.sh runs
with BRENNAN_SMOKE=1. Prints; exits non-zero when a check fails.

  python brennan_smoke_load.py --data <root>          core env: what `synaptext fetch brennan2019` left under <root>, the
                                                      download/ layout `setup.sh prepare E4.6` built, Deep Blue v1's
                                                      proc.zip's sha256 and git blob (exit 1 unless the blob is the one
                                                      at its commit), and the data block the E4.6 record would carry
                                                      (run_brainmagick.brennan_data)
  python brennan_smoke_load.py --load <bm> <root>     brainmagick's env (Python 3.8), with the patched brainmagick
                                                      worktree <bm>: every recording brainmagick's study class finds under
                                                      <root>/download, loaded through patch 02 (`iter`, `_load_raw`,
                                                      `_load_events`); exit 1 unless they are exactly used.txt's
  python brennan_smoke_load.py --result <seed dir>    core env: the seed's training and eval log lines, its metrics (not
                                                      a result), and what its train.json holds: the patches the worktree
                                                      held, the wav2vec 2.0 revision it loaded and brainmagick's own
                                                      recording count; exit 1 if a record of its run id was written
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOG_LINES = re.compile(r"loss|epoch|summary|recording|segment|error|traceback", re.I)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def data(root: Path) -> int:
    files = [p for d in ("nm000180", "deepblue") for p in sorted((root / d).rglob("*")) if p.is_file()]
    print(f"[smoke] fetched: {sum(p.stat().st_size for p in files)} bytes in {len(files)} files")
    dl = root / "download"
    print(f"[smoke] layout of {dl}:")
    for p in sorted(dl.iterdir()):
        what = f"-> {os.readlink(p)}" if p.is_symlink() else "dir" if p.is_dir() else f"{p.stat().st_size} bytes"
        print(f"[smoke]   {p.name} {what}")
    subs = sorted(p.name for p in (dl / "nm000180").iterdir() if p.is_symlink())
    print(f"[smoke] {len(subs)} recording links: {' '.join(subs)}")
    print(f"[smoke] through the links: {len(list((dl / 'proc').glob('S*.mat')))} proc files, "
          f"{len(list((dl / 'audio').glob('*.wav')))} wavs, CSV {(dl / 'AliceChapterOne-EEG.csv').stat().st_size} bytes")
    sys.path.insert(0, str(REPO))
    from families.listening_meg.check_brennan import V1_PROC_BLOB, V1_PROC_COMMIT, V1_PROC_ZIP, git_blob_sha1
    from families.listening_meg.run_brainmagick import brennan_data

    z = (root / V1_PROC_ZIP).read_bytes()
    blob = git_blob_sha1(z)
    print(f"[smoke] {V1_PROC_ZIP}: {len(z)} bytes, sha256 {hashlib.sha256(z).hexdigest()}, git blob {blob}; "
          f"SeanNobel/speech-decoding@{V1_PROC_COMMIT[:7]} data/Brennan2018/proc.zip is blob {V1_PROC_BLOB}: "
          f"{'equal' if blob == V1_PROC_BLOB else 'DIFFERENT'}")
    if blob != V1_PROC_BLOB:
        return 1

    d = brennan_data(root)
    print("[smoke] record data: " + json.dumps({k: d[k] for k in ("n_recordings", "excluded_recordings", "data_check",
                                                                  "deviations")}))
    return 0


def load(bm: Path, root: Path) -> int:
    os.chdir(bm)
    sys.path.insert(0, str(bm))
    from bm import env
    from bm.studies.brennan2019 import Brennan2019Recording

    env.studies = {**env.studies, "brennan2019": root}
    used = sorted((root / "used.txt").read_text().split())
    recs = sorted(Brennan2019Recording.iter(), key=lambda r: r.subject_uid)
    ids = [r.subject_uid for r in recs]
    print(f"[smoke] brainmagick iter: {len(ids)} recordings; the same as used.txt: {ids == used}", flush=True)
    for r in recs:
        raw, ev = r._load_raw(), r._load_events()
        sfreq = raw.info["sfreq"]
        kinds = ev["kind"].value_counts().to_dict() if "kind" in ev.columns else {}
        print(f"[smoke]   {r.subject_uid}: {len(raw.ch_names)} channels (last {raw.ch_names[-1]}), {raw.n_times} "
              f"samples at {sfreq:.0f} Hz = {raw.n_times / sfreq:.2f} s; {len(ev)} events {kinds}", flush=True)
    return 0 if ids == used else 1


def result(seed: Path) -> int:
    log = seed / "log"
    print(f"[smoke] training and eval log lines ({log}):")
    lines = [ANSI.sub("", x) for x in log.read_text(errors="replace").splitlines() if LOG_LINES.search(x)]
    for x in lines[-60:]:
        print(f"[smoke]   {x}")
    r = json.loads((seed / "result.json").read_text())["result"]
    print(f"[smoke] {seed.name} (smoke, not a result): top1 {r['top1']:.4f} top10 {r['top10']:.4f} of "
          f"{r['n_candidates']} candidates; null p {r['null']['top1']['p']:.4f}; train {r['train_secs']} s")
    t = json.loads((seed / "train.json").read_text())
    b = t.get("bm_recordings") or {}
    print(f"[smoke] {seed.name} train.json: held_patches {t.get('held_patches')}; wav2vec_revision "
          f"{t.get('wav2vec_revision')}; brainmagick loaded {b.get('loaded')} recordings, left out {b.get('left_out')} "
          f"({b.get('lines')} lines)")
    rec = REPO / "results" / "listening_meg" / "brainmagick_brennan" / f"{seed.parent.name}.json"
    if rec.exists():
        print(f"[smoke] UNEXPECTED: a record was written: {rec}")
        return 1
    print(f"[smoke] no record written for {seed.parent.name} (--no-record)")
    return 0


def main(argv) -> int:
    if len(argv) == 2 and argv[0] == "--data":
        return data(Path(argv[1]))
    if len(argv) == 3 and argv[0] == "--load":
        return load(Path(argv[1]), Path(argv[2]))
    if len(argv) == 2 and argv[0] == "--result":
        return result(Path(argv[1]))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
