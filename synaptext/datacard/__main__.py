"""python -m synaptext.datacard add|check|list|show|protocol-new|view-spec|example --workspace W ...: one JSON document on
stdout, its exit code.

Started by `synaptext data`, `synaptext protocol new` and `synaptext dev setup` (crates/bench-cli/src/data.rs), which
resolve the workspace and the interpreter; usable by itself the same way. Exit codes: 0 ok (warnings allowed),
1 refused or an error, 3 a reader's module is missing.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from . import CARD, FILES, ITEMS, LABELS, MODALITIES, RECORDINGS, TASKS, ACCESS
from . import keys as K
from . import readers as R
from . import rules as RU
from . import protocols as P
from . import store as S


def _summary(rec_rows, items, labels):
    ch = defaultdict(set)
    for r in rec_rows:
        for kv in (r["channels"].split(",") if r["channels"] not in ("", "-") else []):
            k, v = kv.split("=")
            ch[k].add(int(v))
    hz = sorted({float(r["sampling_hz"]) for r in rec_rows if r["sampling_hz"] not in ("n/a", "")})
    dur = sum(float(r["duration_s"]) for r in rec_rows if r["duration_s"] not in ("n/a", ""))
    return {"participants": len({r["participant"] for r in rec_rows}),
            "sessions": len({(r["participant"], r["session"]) for r in rec_rows}),
            "recordings": len(rec_rows), "items": len(items), "distinct_labels": len(set(labels.values())),
            "duration_s": round(dur, 3), "sampling_hz": hz,
            "channels": {k: sorted(v) for k, v in sorted(ch.items())},
            "preprocessing": sorted({r["preprocessing"] for r in rec_rows})}


def _lines(head, results):
    out = [head]
    for r in results:
        if not r["ok"]:
            out.append(f"  [{r['severity']}] {r['id']}: " + "; ".join(r["messages"]))
    return out


def _rec_dicts(recs):
    rows = S.recording_rows(recs)
    for row, r in zip(rows, recs):
        row.update(header_error=r.header_error, missing_module=r.missing_module)
    return rows


def _build(name, key_name, sc):
    groups = sc.options["group_columns"]
    rec_rows = _rec_dicts(sc.recordings)
    item_rows = S.item_rows(name, sc.items, groups, lambda lab: K.text_key(lab, key_name), K.sha256_text)
    labels = {it.id(name): it.label for it in sc.items}
    return rec_rows, item_rows, labels, groups


def cmd_add(a):
    doc = {"command": "data add", "dry_run": a.dry_run}
    if not S.NAME.match(a.name):
        return _error(doc, f"--name {a.name!r}: 1-64 of a-z, 0-9, '_' or '-', starting with a letter or digit")
    dest = S.datasets_dir(a.workspace) / a.name
    doc.update(dataset=f"local:{a.name}", path=str(dest))
    if dest.exists() and not (a.replace or a.dry_run):
        return _error(doc, f"local:{a.name} exists ({dest}); pass --replace to add it again")
    root = Path(a.dir).expanduser().resolve()
    if not root.is_dir():
        return _error(doc, f"{root}: not a directory")
    try:
        sc = R.scan(root, a.modality, a.layout, a.label_column, a.item_column, a.item_value, a.group,
                    a.preprocessing)
    except (R.LayoutError, OSError) as e:
        return _error(doc, str(e))
    rep = RU.Report()
    rep.run("files_match")
    rep.run("events_readable")
    for rule, msg, refs in sc.problems:
        rep.add(rule, msg, refs)
    about = {"title": a.title or a.name, "licence": a.licence or "", "access": a.access or "",
             "consent_note": a.consent_note or "", "source": a.source or "", "citation": a.citation or ""}
    RU.check_card(rep, about)
    rec_rows, item_rows, labels, groups = _build(a.name, K.text_key_name(a.task), sc)
    RU.check_recordings(rep, a.modality, rec_rows)
    RU.check_items(rep, a.task, rec_rows, item_rows, labels)
    code = rep.exit_code()
    summary = _summary(rec_rows, item_rows, labels)
    doc.update(reader=sc.reader, root=str(root), summary=summary, checks=rep.results(), exit_code=code,
               ok=code == 0, written=False)
    head = (f"local:{a.name}: {summary['items']} items, {summary['participants']} participants, "
            f"{summary['recordings']} recordings ({sc.reader})")
    if code == 0 and not a.dry_run:
        rec_tsv = S.tsv_bytes(S.RECORDING_COLUMNS, rec_rows)
        frows = S.files_rows(root, sc.files)
        tables = {FILES: S.tsv_bytes(S.FILES_HEADER, frows), RECORDINGS: rec_tsv,
                  ITEMS: S.tsv_bytes(S.ITEM_COLUMNS + tuple(groups), item_rows),
                  LABELS: S.labels_bytes(a.name, sc.items)}
        meta = {"_n_files": len(frows), "_bytes": sum(r["bytes"] for r in frows), "_n_recs": len(rec_rows),
                "_n_items": len(item_rows), "_n_distinct": summary["distinct_labels"]}
        card = S.new_card(a.name, a.modality, a.task, sc.reader, root, K.text_key_name(a.task), about,
                          {k: v for k, v in summary.items() if k != "items"}, sc.options, {**tables, **meta})
        S.write_dataset(dest, card, tables, replace=a.replace)
        doc.update(written=True, content_sha256=card["content_sha256"])
        head = "added " + head + f" → {dest}"
    elif code:
        head = "refused " + head + "; nothing written"
    else:
        head = "dry run " + head + "; nothing written"
    doc["lines"] = _lines(head, doc["checks"])
    return doc, code


def _load(workspace, ref):
    d = S.datasets_dir(workspace) / S.name_of(ref)
    if not (d / CARD).is_file():
        raise FileNotFoundError(f"no dataset {ref} under {S.datasets_dir(workspace)} (synaptext data list shows them)")
    return d, S.read_card(d)


def cmd_check(a):
    doc = {"command": "data check", "dataset": f"local:{S.name_of(a.dataset)}", "deep": a.deep}
    try:
        d, card = _load(a.workspace, a.dataset)
    except FileNotFoundError as e:
        return _error(doc, str(e))
    if card.get("text_key") not in K.KEYS:
        return _error(doc, f"{doc['dataset']}: its text_key {card.get('text_key')!r} is not one of "
                           f"{', '.join(K.KEYS)}")
    rep = RU.Report()
    rep.run("tables_match")
    for key, fname in (("files", FILES), ("recordings", RECORDINGS), ("items", ITEMS), ("labels", LABELS)):
        if not (d / fname).is_file() or S.sha256_file(d / fname) != card[key]["sha256"]:
            rep.add("tables_match", f"{fname} differs from the card's sha256", [fname])
    if S.content_sha256(card) != card.get("content_sha256"):
        rep.add("tables_match", "content_sha256 differs from the card's tables and [events]")
    if rep.found.get("tables_match"):
        doc.update(checks=rep.results(), exit_code=1, ok=False, lines=_lines("refused: the tables changed",
                                                                            rep.results()))
        return doc, 1
    files, recs, _, items, labels = S.read_tables(d)
    root = Path(card["root"])
    _check_files(rep, root, files, card["reader"], a.deep)
    task, modality = card["task"], card["modality"]
    if a.deep:
        rep.run("rescan_matches")
        ev = card["events"]
        try:
            sc = R.scan(root, modality, ev.get("layout", "auto"), ev.get("label_column") or None,
                        ev.get("item_column") or None, ev.get("item_values") or [], ev.get("group_columns") or [],
                        ev.get("preprocessing") or None)
        except (R.LayoutError, OSError) as e:  # OSError: the folder is gone (files_match lists its files)
            rep.add("rescan_matches", f"the files no longer read: {e}")
        else:
            rec_rows, item_rows, new_labels, groups = _build(card["name"], card["text_key"], sc)
            pairs = ((RECORDINGS, S.tsv_bytes(S.RECORDING_COLUMNS, rec_rows), card["recordings"]["sha256"]),
                     (ITEMS, S.tsv_bytes(S.ITEM_COLUMNS + tuple(groups), item_rows), card["items"]["sha256"]),
                     (LABELS, S.labels_bytes(card["name"], sc.items), card["labels"]["sha256"]))
            for fname, data, want in pairs:
                if S.sha256_bytes(data) != want:
                    rep.add("rescan_matches", f"reading the files again changes {fname}", [fname])
            if rep.found.get("rescan_matches"):
                for _, msg, refs in sc.problems:
                    rep.add("rescan_matches", msg, refs)
            recs = rec_rows
    RU.check_card(rep, card.get("about", {}))
    RU.check_recordings(rep, modality, recs)
    RU.check_items(rep, task, recs, items, labels)
    code = rep.exit_code()
    doc.update(path=str(d), content_sha256=card["content_sha256"], checks=rep.results(), exit_code=code,
               ok=code == 0)
    doc["lines"] = _lines(f"{doc['dataset']}: {'ok' if code == 0 else 'refused'} ({len(items)} items, "
                          f"{len(files)} files{', re-read' if a.deep else ''})", doc["checks"])
    return doc, code


def _check_files(rep, root, files, reader, deep):
    rep.run("files_match")
    missing, changed = [], []
    for row in files:
        p = root / row["path"]
        if not p.is_file():
            missing.append(row["path"])
            continue
        st = p.stat()
        if st.st_size != int(row["bytes"]):
            changed.append(row["path"])
        elif (deep or S.mtime_of(st) != row["mtime"]) and S.sha256_file(p) != row["hash"]:
            changed.append(row["path"])
    if missing:
        rep.add("files_match", f"{len(missing)} files are missing", missing)
    if changed:
        rep.add("files_match", f"{len(changed)} files changed since they were added", changed)
    if reader.startswith("bids-") and root.is_dir():
        added = sorted(set(R.bids_files(root)) - {r["path"] for r in files})
        if added:
            rep.add("files_match", f"{len(added)} files were added under the root (synaptext data add --replace)", added)


EXAMPLES = ("eeg-classes",)


def cmd_example(a):
    """A synthetic dataset to try the toolkit on (synaptext/examples/synthetic_eeg.py), written into a.dir."""
    from ..examples import synthetic_eeg
    doc = {"command": "data example", "example": a.example}
    try:
        made = synthetic_eeg.eeg_classes(Path(a.dir).resolve())
    except SystemExit as e:
        return _error(doc, str(e.code))
    doc.update(made, ok=True, exit_code=0, lines=[
        f"wrote {made['dir']}: synthetic EEG (never real recordings), {made['participants']} participants, "
        f"{made['recordings']} runs, {made['items']} one-second items of classes {', '.join(made['classes'])}",
        f"next: synaptext data add {a.dir} --name <name> --modality eeg --task classes --licence CC0-1.0 "
        "--access public"])
    return doc, 0


def cmd_list(a):
    out = []
    base = S.datasets_dir(a.workspace)
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        if not (d / CARD).is_file():
            continue
        try:
            c = S.read_card(d)
        except Exception as e:  # noqa: BLE001 - a broken card is listed, not fatal
            out.append({"id": f"local:{d.name}", "path": str(d), "error": f"{type(e).__name__}: {e}"})
            continue
        s = c.get("summary", {})
        out.append({"id": c["id"], "modality": c["modality"], "task": c["task"], "reader": c["reader"],
                    "items": c["items"]["n"], "participants": s.get("participants"),
                    "recordings": c["recordings"]["n"], "access": c.get("about", {}).get("access"),
                    "licence": c.get("about", {}).get("licence"), "content_sha256": c["content_sha256"],
                    "path": str(d)})
    lines = [f"{len(out)} datasets under {base}"] + [
        f"  {x['id']:<28} {x.get('modality', '?'):<5} {x.get('task', '?'):<10} {x.get('items', '?'):>8} items  "
        f"{x.get('access', '?')}" for x in out]
    return {"command": "data list", "ok": True, "exit_code": 0, "root": str(base), "datasets": out,
            "lines": lines}, 0


def cmd_show(a):
    doc = {"command": "data show", "dataset": f"local:{S.name_of(a.dataset)}"}
    try:
        d, card = _load(a.workspace, a.dataset)
    except FileNotFoundError as e:
        return _error(doc, str(e))
    doc.update(ok=True, exit_code=0, path=str(d), card=card)
    doc["lines"] = [f"{card['id']} ({d})", (d / CARD).read_text(encoding="utf-8")]
    return doc, 0


def cmd_protocol_new(a):
    doc = {"command": "protocol new", "dry_run": a.dry_run}
    fractions = None
    if a.fractions:
        try:
            fractions = [float(x) for x in a.fractions.split(",")]
        except ValueError:
            return _error(doc, "--fractions is three numbers, train,val,test, such as 80,10,10")
    if fractions and (a.test or a.val):
        return _error(doc, "give either --test/--val or --fractions, not both")
    try:
        r = P.build(a.repo, a.workspace, a.data, a.held_out, a.test, a.val, fractions, a.seed, a.template, a.name,
                    a.version, a.dry_run, splitter=a.splitter, project=a.project)
    except (P.ProtocolError, FileNotFoundError) as e:
        return _error(doc, str(e))
    doc.update(r)
    code = 1 if r["problems"] else 0
    c = r["counts"]
    roles = ", ".join(f"{k} {c['by_role'][k]}" for k in P.ROLES)
    if code:
        head = f"refused: {'; '.join(r['problems'])}; nothing written"
    elif r.get("existing"):
        head = f"{r['id']} already has this split ({r['path']}); nothing written"
    else:
        head = (f"{'dry run ' if a.dry_run else ''}{r['id']}: {roles} items; "
                f"{sum(c['excluded'].values())} excluded (disjoint on {r['disjoint_on']}); template {r['template']}")
        if r["written"]:
            head += f" -> {r['path']}"
    doc.update(ok=code == 0, exit_code=code, lines=[head] + ([f"note: {r['note']}"] if r["note"] else []))
    return doc, code


def cmd_view_spec(a):
    """The view spec of a local protocol, written to --out (synaptext dev setup; docs/views.md)."""
    from . import views as V
    doc = {"command": "view spec", "protocol": a.protocol}
    try:
        spec = V.write_spec(a.workspace, a.protocol, a.out)
    except V.ViewError as e:
        return _error(doc, str(e))
    roles = {}
    for r in spec["recordings"]:
        roles[r["role"]] = roles.get(r["role"], 0) + 1
    doc.update(ok=True, exit_code=0, path=str(a.out), spec_sha256=spec["spec_sha256"], dataset=spec["dataset"],
               dataset_sha256=spec["dataset_sha256"], modality=spec["modality"], task=spec["task"],
               protocol_sha256=spec["protocol_sha256"], recordings=len(spec["recordings"]), by_role=roles,
               lines=[f"view spec of {a.protocol}: {len(spec['recordings'])} recordings "
                      f"({', '.join(f'{k} {v}' for k, v in sorted(roles.items()))}) -> {a.out}"])
    return doc, 0


def _error(doc, msg, code=1):
    doc.update(ok=False, error=msg, exit_code=code, lines=[f"error: {msg}"])
    return doc, code


def parser():
    ap = argparse.ArgumentParser(prog="python -m synaptext.datacard", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("dir")
    add.add_argument("--modality", required=True, choices=MODALITIES)
    add.add_argument("--task", required=True, choices=TASKS)
    add.add_argument("--name", required=True)
    add.add_argument("--layout", default="auto", choices=("auto", "bids", "minimal"))
    add.add_argument("--title")
    add.add_argument("--licence")
    add.add_argument("--access", choices=ACCESS)
    add.add_argument("--consent-note")
    add.add_argument("--source")
    add.add_argument("--citation")
    add.add_argument("--label-column")
    add.add_argument("--item-column")
    add.add_argument("--item-value", action="append", default=[])
    add.add_argument("--group", action="append", default=None)
    add.add_argument("--preprocessing")
    add.add_argument("--replace", action="store_true")
    add.add_argument("--dry-run", action="store_true")
    chk = sub.add_parser("check")
    chk.add_argument("dataset")
    chk.add_argument("--deep", action="store_true")
    sub.add_parser("list")
    show = sub.add_parser("show")
    show.add_argument("dataset")
    pn = sub.add_parser("protocol-new")
    pn.add_argument("--data", required=True)
    pn.add_argument("--held-out", choices=P.SPLITTERS)
    pn.add_argument("--splitter", help="a plugin splitter, <plugin>:<name>@<n>; it holds out its own unit")
    pn.add_argument("--project", help="the directory whose synaptext-plugins.toml is read (default: the current one)")
    pn.add_argument("--test", action="append", default=[])
    pn.add_argument("--val", action="append", default=[])
    pn.add_argument("--fractions")
    pn.add_argument("--seed", type=int, default=0)
    pn.add_argument("--template")
    pn.add_argument("--name")
    pn.add_argument("--version", type=int)
    pn.add_argument("--dry-run", action="store_true")
    pn.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    vs = sub.add_parser("view-spec")
    vs.add_argument("--protocol", required=True)
    vs.add_argument("--out", required=True)
    ex = sub.add_parser("example")
    ex.add_argument("example", choices=EXAMPLES)
    ex.add_argument("dir")
    for p in (add, chk, show, sub.choices["list"], pn, vs, ex):
        p.add_argument("--workspace", required=True)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "add" and a.item_value and not a.item_column:
        doc, code = _error({"command": "data add"}, "--item-value needs --item-column")
    else:
        doc, code = {"add": cmd_add, "check": cmd_check, "list": cmd_list, "show": cmd_show,
                     "protocol-new": cmd_protocol_new, "view-spec": cmd_view_spec, "example": cmd_example}[a.cmd](a)
    print(json.dumps(doc, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
