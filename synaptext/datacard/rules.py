"""The rules of `synaptext data add` and `synaptext data check` (docs/data.md §4). Each has a stable id and a severity:
`refuse` (the dataset is not written, or `check` exits 1), `cannot` (this machine lacks a reader's module: exit 3)
or `warn` (reported, exit 0). Messages carry counts and references (`recording 3`, item ids), never label text and
never a participant code that a rule found to be more than a code.
"""
import re
from collections import defaultdict

from . import ACCESS, TEXT_TASKS
from . import keys as K

CODE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
MAX_REFS = 5
EXTRAS = ("nibabel", "h5py")  # optional extras of the core env (pyproject.toml, synaptext setup core --extra)
ORDER = ("files_match", "tables_match", "rescan_matches", "card_complete", "pseudonymised_codes",
         "recordings_unique", "reader_available", "headers_readable", "events_readable", "items_present",
         "labels_present", "text_key_present", "onsets_inside", "sampling_consistent", "tr_consistent",
         "voxels_consistent", "meg_sss", "task_shape", "events_present", "shared_text_keys", "single_participant")
SEVERITY = {"reader_available": "cannot", "events_present": "warn", "shared_text_keys": "warn",
            "single_participant": "warn"}
DOC = {
    "files_match": "every file the dataset rests on is there, unchanged, and no file was added (BIDS)",
    "tables_match": "the tables match the hashes in the card",
    "rescan_matches": "reading the files again gives the same recordings, items and labels (--deep)",
    "card_complete": "[about] has licence, access (public, on-request or private) and, unless public, consent_note",
    "pseudonymised_codes": "participant, session and run codes are 1-64 letters, digits, '.', '_', '+' or '-'",
    "recordings_unique": "no two recordings have the same participant, session and run (item ids are made of them)",
    "reader_available": "the Python modules the readers need are installed",
    "headers_readable": "every recording's header can be read",
    "events_readable": "every events file reads as a table, with the columns asked for and a numeric onset on every "
                       "item row",
    "items_present": "the dataset has at least one item",
    "labels_present": "every item has a label, and the label store has exactly the index's items",
    "text_key_present": "words, sentences and stories: every label has a letter or digit, so a text key of its own",
    "onsets_inside": "every item starts and ends inside its recording",
    "sampling_consistent": "each header's sampling rate equals the one recordings.tsv or the sidecar declares",
    "tr_consistent": "fMRI: one TR per participant",
    "voxels_consistent": "fMRI: one voxel count per participant (the runs of a participant share one grid or mask)",
    "meg_sss": "no MEG recording has coil-type 3022 magnetometers without SSS (preprocessing none)",
    "task_shape": "words: one token per label; sentences: not all single tokens; class tasks: 2+ classes of 10+ items",
    "events_present": "every recording has an events file",
    "shared_text_keys": "label keys shared across participants (expected for reading and listening; it decides which "
                        "held-out units are leak-free)",
    "single_participant": "more than one participant (with one, per-participant statistics have n = 1)",
}
TOL_S = 1e-6


class Report:
    def __init__(self):
        self.found = defaultdict(list)  # rule -> [(message, refs)]
        self.ran = set()

    def run(self, rule):
        self.ran.add(rule)

    def add(self, rule, message, refs=()):
        self.ran.add(rule)
        self.found[rule].append((message, list(refs)))

    def results(self):
        out = []
        for r in ORDER:
            if r not in self.ran:
                continue
            hits = self.found.get(r, [])
            refs = [x for _, rs in hits for x in rs]
            out.append({"id": r, "severity": SEVERITY.get(r, "refuse"), "ok": not hits, "rule": DOC[r],
                        "n": len(hits), "messages": [m for m, _ in hits][:MAX_REFS],
                        "refs": list(dict.fromkeys(refs))[:MAX_REFS]})
        return out

    def exit_code(self):
        res = self.results()
        if any(not r["ok"] and r["severity"] == "cannot" for r in res):
            return 3
        return 1 if any(not r["ok"] and r["severity"] == "refuse" for r in res) else 0


def _f(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None if str(v) in ("n/a", "", "-") else float(v)


def check_card(rep, about):
    rep.run("card_complete")
    if not str(about.get("licence", "")).strip():
        rep.add("card_complete", "[about] licence is empty (write \"none\" to keep the dataset unshareable)")
    if about.get("access") not in ACCESS:
        rep.add("card_complete", f"[about] access is not one of {', '.join(ACCESS)}")
    elif about.get("access") != "public" and not str(about.get("consent_note", "")).strip():
        rep.add("card_complete", "[about] consent_note is empty (required unless access is public)")


def check_recordings(rep, modality, recs):
    """recs: dicts with the recordings.tsv columns (plus header_error and missing_module while adding)."""
    for r in ("pseudonymised_codes", "reader_available", "headers_readable", "sampling_consistent", "events_present"):
        rep.run(r)
    if modality == "meg":
        rep.run("meg_sss")
    if modality == "fmri":
        rep.run("tr_consistent")
        rep.run("voxels_consistent")
        _fmri_consistent(rep, recs)
    _recordings_unique(rep, recs)
    for n, r in enumerate(recs, 1):
        ref = f"recording {n}"
        bad = [k for k in ("participant", "session", "run") if not CODE.match(str(r[k]))]
        if bad:
            rep.add("pseudonymised_codes", f"{ref}: its {' and '.join(bad)} code is not a plain code", [ref])
        if r.get("missing_module"):
            m = r["missing_module"]
            how = (f"an optional extra of the core env: synaptext setup core --extra {m}" if m in EXTRAS
                   else "the core env has it: synaptext setup core")
            rep.add("reader_available", f"{ref}: needs the Python module {m} ({how})", [ref])
        elif r.get("header_error") and r.get("header_error") != "missing file":
            rep.add("headers_readable", f"{ref}: {r['header_error']}", [ref])
        dec, got = _f(r.get("declared_hz")), _f(r.get("sampling_hz"))
        if dec is not None and got is not None and abs(dec - got) > 1e-6 * max(1.0, dec):
            rep.add("sampling_consistent", f"{ref}: the header says {got:g} Hz, the layout declares {dec:g} Hz", [ref])
        if str(r.get("events", "")) in ("", "-"):
            rep.add("events_present", f"{ref}: no events file, so no items", [ref])
        if modality == "meg" and int(r.get("coil_3022") or 0) > 0 and str(r.get("preprocessing")) == "none":
            rep.add("meg_sss", f"{ref}: {r['coil_3022']} magnetometers of coil type 3022 and no SSS; pass the "
                               "recording through MaxFilter (or mne.preprocessing.maxwell_filter) first, or pass "
                               "--preprocessing if it was", [ref])


def _recordings_unique(rep, recs):
    """An item's id is its recording's codes and an index, so two recordings with one set of codes would share ids:
    their labels would overwrite each other, and each would get the items of both."""
    rep.run("recordings_unique")
    by_code = defaultdict(list)
    for n, r in enumerate(recs, 1):
        by_code[(r["participant"], r["session"], r["run"])].append(f"recording {n}")
    for refs in by_code.values():
        if len(refs) > 1:
            rep.add("recordings_unique", f"{_first(refs)}: the same participant, session and run; give each recording "
                                         "a run code of its own, and list a recording saved in two formats once (in BIDS, keep "
                                         "one file of it under the datatype folder and move the other to sourcedata/ "
                                         "or derivatives/)", refs)


def _fmri_consistent(rep, recs):
    by = defaultdict(lambda: (set(), set()))
    for r in recs:
        hz, nv = _f(r.get("sampling_hz")), int(_f(r.get("n_channels")) or 0)
        if hz:
            by[r["participant"]][0].add(round(1.0 / hz, 6))
        if nv:
            by[r["participant"]][1].add(nv)
    for p, (trs, vox) in sorted(by.items()):
        if len(trs) > 1:
            rep.add("tr_consistent", f"participant {p}: {len(trs)} TRs ({', '.join(f'{t:g}' for t in sorted(trs))} s)",
                    [p])
        if len(vox) > 1:
            rep.add("voxels_consistent", f"participant {p}: {len(vox)} voxel counts "
                                         f"({', '.join(str(v) for v in sorted(vox))})", [p])


def check_items(rep, task, recs, items, labels):
    """items: dicts with the items.tsv columns; labels: id -> label text (never reported)."""
    for r in ("items_present", "labels_present", "onsets_inside", "task_shape", "shared_text_keys",
              "single_participant"):
        rep.run(r)
    if not items:
        rep.add("items_present", "no items: check the events files and --item-column / --item-value")
        return
    ids = [it["id"] for it in items]
    empty = [i for i in ids if not labels.get(i, "")]
    if empty:
        rep.add("labels_present", f"{len(empty)} items have an empty label", empty)
    if set(labels) != set(ids):
        rep.add("labels_present", f"the label store has {len(set(labels) - set(ids))} ids the index lacks and lacks "
                                  f"{len(set(ids) - set(labels))} of its ids")
    if task in TEXT_TASKS:
        rep.run("text_key_present")
        bare = [i for i in ids if labels.get(i, "") and not K.loose2(labels[i])]
        if bare:
            rep.add("text_key_present", f"{len(bare)} items have a label without a letter or digit ({_first(bare)}); "
                                        "leave them out of the events files", bare)
    dur = {(r["participant"], r["session"], r["run"]): _f(r.get("duration_s")) for r in recs}
    outside = []
    for it in items:
        d = dur.get((it["participant"], it["session"], it["run"]))
        on, du = _f(it["onset_s"]), _f(it["duration_s"]) or 0.0
        if on is None or on < -TOL_S or (d is not None and on + du > d + TOL_S):
            outside.append(it["id"])
    if outside:
        rep.add("onsets_inside", f"{len(outside)} items start or end outside their recording", outside)
    _task_shape(rep, task, [(i, labels.get(i, "")) for i in ids])
    by_key = defaultdict(set)
    for it in items:
        by_key[it["text_key_sha256"]].add(it["participant"])
    shared = sum(1 for ps in by_key.values() if len(ps) > 1)
    if shared and task in TEXT_TASKS:
        rep.add("shared_text_keys", f"{shared} of {len(by_key)} label keys occur for more than one participant")
    if len({it["participant"] for it in items}) == 1:
        rep.add("single_participant", "one participant only")


def _first(ids):
    return ", ".join(ids[:MAX_REFS]) + (" ..." if len(ids) > MAX_REFS else "")


# Thai, Lao, Burmese, Khmer, kana and Han: a sentence in them has no spaces.
_UNSPACED = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
                       "\U00020000-\U0003ffff]")


def _is_phrase(label):
    """More than one token, or more than four characters of a script written without spaces (few words are longer)."""
    return len(label.split()) > 1 or len(_UNSPACED.findall(label)) > 4


def _task_shape(rep, task, labelled):
    labelled = [(i, lab) for i, lab in labelled if lab]
    if not labelled:
        return
    multi = [i for i, lab in labelled if len(lab.split()) > 1]
    if task == "words" and multi:
        rep.add("task_shape", f"{len(multi)} items of a words dataset have more than one token", multi)
    if task == "sentences" and not any(_is_phrase(lab) for _, lab in labelled):
        rep.add("task_shape", "every label of a sentences dataset is a single token (a words dataset?)")
    if task in ("phonemes", "classes", "speech"):
        counts = defaultdict(int)
        for _, lab in labelled:
            counts[lab] += 1
        small = sum(1 for c in counts.values() if c < 10)
        if len(counts) < 2:
            rep.add("task_shape", f"a {task} dataset needs at least two classes; it has {len(counts)}")
        elif small and task != "speech":
            rep.add("task_shape", f"{small} of {len(counts)} classes have fewer than 10 items")
