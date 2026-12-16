#!/usr/bin/env python
"""The split manifest of a ZuCo protocol: the units Wang's loader builds from the protocol's view, their roles and
label hashes (docs/design/dev-layer.md 3.4, 3.8 and 3.11; pipeline/protocols/splits/<protocol>.json).

A unit is one sentence slot of one participant, with the id ``zuco1/<task>/<slot>/<subject>``: slot is the sentence
index in the view's pickle (its file order, four digits) and subject the participant. The ids come from upstream
``data.ZuCo_dataset`` itself. Its ``get_input_sample`` is wrapped while the dataset of each phase is built (the
tagging upstream_shim.install_variant uses), so a unit is listed exactly when the authors' loader keeps it, in the
loader's order.

Each unit carries:
  * ``role``: the protocol's name for the loader's phase (train, val = upstream dev, test);
  * ``participant``;
  * ``label_sha256``: sha256 of the UTF-8 bytes of that subject's sentence ``content`` at that slot, unmodified;
  * ``text_key_sha256``: sha256 of split_audit.loose of it (case, accents, punctuation and spacing ignored), so that
    ``synaptext check`` can look for a text shared between two roles without the text.
No sentence text is written.

The protocol's ``[exclude] units`` (pipeline/protocols/<protocol>.toml) are left out: each is set to None in the loaded view
before the loader runs, so upstream skips it as it skips a missing sample, and its slot keeps its position (the
80/10/10 cut does not move). The manifest lists them under ``excluded`` with the role their slot would have had.

Labels that are not their slot's canonical sentence (the text most subjects have there, which make_disjoint_split.py
grouped by) are listed under ``not_canonical``: id, role and the difflib ratio (``ratio``, below) between the loose
forms of the label and the canonical sentence. Ids and numbers only.

Checked before anything is written:
  * every view pickle's sha256 equals the one the E2.5 record holds, so the manifest describes E2.5's split;
  * every excluded id is a sample of the view, named once;
  * each task's slots per phase are the upstream 80/10/10 file-order cut of the view (split_audit.wang_dividers);
  * the loader's sample count per phase equals the number of units listed for it;
  * no text key is shared between two roles, and no two labels in two roles match at a difflib ratio >= 0.9 between
    their loose forms (make_disjoint_split.py's threshold, applied to each unit's own label rather than to the slot's
    canonical sentence, and scored by ``ratio``: without difflib's autojunk and in both orders, so stricter than
    make_disjoint_split.py's own check). If either fails, the job prints a "[units-diag] " line before it stops: for
    each shared key the units that carry it (id, role, canonical or variant), and for each near match the two units
    and the ratio; ids, hashes and numbers only. If both pass, a "[units-gate] " line gives the margin: the two
    units in two roles whose differing labels are closest, and their ratio.
The upstream loader's own prints (it quotes each sentence it discards) are swallowed, so no sentence text reaches the
job log either.
The file is a function of the view and the upstream loader only: no time, host or commit in it, so a rebuild from the
same view gives the same bytes and the same sha256.

Runs in the reading_eeg_wang env (Python 3.8: it imports the upstream clone and the BART tokenizer), from
pipeline/pipelines/zuco_units.toml:
  python families/reading_eeg/dev/units.py --view <view root> \\
      --upstream $SYNAPTEXT_ROOT/upstream/MikeWangWZHL__EEG-To-Text \\
      --e25-record results/reading_eeg/disjoint_split_e25/<run id>.json \\
      --protocol zuco1-srnrtsr-disjoint@1 --out <file>
The build also writes <file>.built-by: the commit of this checkout (the COMMIT file of an Azure ML snapshot, else git)
and the sha256 of units.py. A job whose files cannot be read back (Azure ML) hands the file over in its log:
  python families/reading_eeg/dev/units.py --emit <file> --expect-commit <commit>
prints "[manifest-built-by] <commit> <units.py sha256>", then the file framed for a log: "[manifest-begin] <sha256>
<bytes>", gzip + base64 lines "[manifest] ...", "[manifest-sha256] <sha256> <bytes>". It refuses (exit 1) a file that
another commit or another units.py built, so a stage skipped as done on a reused job state cannot hand over a stale
file. The whole log is needed to read it back (logs.sh prints its last 40 lines unless given a count):
  scripts/azure/logs.sh <job> 1000000 > <log>
  python families/reading_eeg/dev/units.py --from-log <log> --out <file>
"""
import argparse
import base64
import collections
import contextlib
import difflib
import gzip
import hashlib
import io
import json
import os
import pickle
import re
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
from make_disjoint_split import FUZZY, canonical  # noqa: E402
from split_audit import loose, wang_dividers  # noqa: E402

TASKS = ("task1-SR", "task2-NR", "task3-TSR")  # the order train_decoding.py loads them for task1_task2_task3
PHASES = (("train", "train"), ("val", "dev"), ("test", "test"))  # protocol role -> upstream phase
DATASET = "zuco1"
MAX_LEN = 56  # data.get_input_sample's max_len: target_ids are padded or cut to this many BART tokens
SCHEMA = "synaptext.split_manifest/1"
CHUNK = 4000


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def unit_id(task, slot, subject):
    return "{}/{}/{:04d}/{}".format(DATASET, task, slot, subject)


def parse_id(uid):
    """(task, slot, subject) of a unit id; SystemExit when it is not one."""
    m = re.match(r"^{}/([^/]+)/(\d{{4}})/([^/]+)$".format(DATASET), uid)
    if not m:
        raise SystemExit("{!r} is not a unit id ({}/<task>/<slot>/<subject>)".format(uid, DATASET))
    return m.group(1), int(m.group(2)), m.group(3)


def exclusions(path):
    """The ids in the protocol file's ``[exclude] units = [...]`` (empty without the table). The Wang env (Python 3.8)
    has no TOML parser, so this reads only that array of strings; `synaptext check` verifies the manifest's ``excluded``
    against the protocol with a real parser, so a misread list fails there."""
    table, inside, ids = None, False, []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not inside and line.startswith("["):
                table = line
                continue
            if table != "[exclude]":
                continue
            if not inside and re.match(r"^units\s*=\s*\[", line):
                inside, line = True, line.split("[", 1)[1]
            if inside:
                ids += re.findall(r'"([^"]+)"', line)
                if "]" in line:
                    inside = False
    return ids


def exclude_units(dicts, tasks, ids):
    """Sets each excluded unit's sample to None in place. Returns {id: (task, slot)}."""
    out = collections.OrderedDict()
    for uid in ids:
        task, slot, subject = parse_id(uid)
        if uid in out:
            raise SystemExit("{}: excluded twice".format(uid))
        if task not in tasks:
            raise SystemExit("{}: task {} is not one of {}".format(uid, task, ", ".join(tasks)))
        d = dicts[tasks.index(task)]
        if subject not in d or not slot < len(d[subject]) or d[subject][slot] is None:
            raise SystemExit("{}: not a sample of the view".format(uid))
        d[subject][slot] = None
        out[uid] = (task, slot)
    return out


def ratio(a, b):
    """difflib's ratio between two loose keys, scored without autojunk, the larger of the two orders.

    With autojunk (difflib's default), a second sequence of 200 or more characters leaves out of its index every
    character that occurs more than len // 100 + 1 times. ratio() can then fall far below the plain ratio: a
    220-character key whose first word differs from the other's scores 0.005 with autojunk and 0.989 without. A loose
    key has no spaces, so about 40 words is enough. Without autojunk the ratio can still depend on the order when
    matching blocks tie, so both orders are scored."""
    return max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(),
               difflib.SequenceMatcher(None, b, a, autojunk=False).ratio())


def near(a, b, cutoff=FUZZY):
    """Whether two loose keys match at ``ratio`` >= cutoff. The quick bounds come first: they do not depend on autojunk
    or on the order, and bound the ratio from above."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sm.real_quick_ratio() >= cutoff and sm.quick_ratio() >= cutoff and ratio(a, b) >= cutoff


def _key_pairs_between_roles(units, keys):
    """(key a, id a, key b, id b) for each pair of differing keys in two roles, the first unit of each key in the
    loader's order."""
    first = collections.OrderedDict((role, collections.OrderedDict()) for role, _ in PHASES)
    for u in units:
        first[u["role"]].setdefault(keys[u["id"]], u["id"])
    roles = list(first)
    for a in range(len(roles)):
        for b in range(a + 1, len(roles)):
            for ka, ia in first[roles[a]].items():
                for kb, ib in first[roles[b]].items():
                    if ka != kb:
                        yield ka, ia, kb, ib


def near_between_roles(units, keys):
    """Pairs of units in two roles whose loose keys differ but match at ``ratio`` >= 0.9: [(id a, id b, ratio)], one
    pair per pair of keys (the first unit of each key in the loader's order)."""
    return [(ia, ib, round(ratio(ka, kb), 3)) for ka, ia, kb, ib in _key_pairs_between_roles(units, keys)
            if near(ka, kb)]


def closest_between_roles(units, keys):
    """The pair of units in two roles whose differing loose keys are closest by ``ratio``: (id a, id b, ratio), or
    None. The pairs are visited in descending order of difflib's quick_ratio, an upper bound of the ratio in either
    order, and the search stops once that bound is no higher than the best ratio found; so the result is the maximum
    over all pairs without scoring all of them."""
    bound = []
    for ka, ia, kb, ib in _key_pairs_between_roles(units, keys):
        bound.append((difflib.SequenceMatcher(None, ka, kb, autojunk=False).quick_ratio(), ka, ia, kb, ib))
    bound.sort(key=lambda x: -x[0])
    best = None
    for q, ka, ia, kb, ib in bound:
        if best is not None and q <= best[2]:
            break
        r = ratio(ka, kb)
        if best is None or r > best[2]:
            best = (ia, ib, r)
    return None if best is None else (best[0], best[1], round(best[2], 3))


def tagged_build(data_mod, dicts, phase, tokenizer):
    """Builds upstream ZuCo_dataset for `phase` with get_input_sample wrapped, and returns what the loader kept, in
    its order, as (task index, subject, slot, content)."""
    where = {}
    for t, d in enumerate(dicts):
        for s, sents in d.items():
            for i, obj in enumerate(sents):
                if obj is not None:
                    where[id(obj)] = (t, s, i, obj["content"])
    kept = []
    orig = data_mod.get_input_sample

    def tagged(sent_obj, *a, **k):
        r = orig(sent_obj, *a, **k)
        if r is not None:
            kept.append(where[id(sent_obj)])
        return r

    data_mod.get_input_sample = tagged
    quiet = io.StringIO()
    try:
        with contextlib.redirect_stdout(quiet):  # upstream prints each discarded sentence's text
            ds = data_mod.ZuCo_dataset(dicts, phase, tokenizer, subject="ALL", eeg_type="GD", setting="unique_sent")
    finally:
        data_mod.get_input_sample = orig
    print("[units] {}: {} lines the upstream loader printed are not shown (they quote sentence text)".format(
        phase, len(quiet.getvalue().splitlines())), file=sys.stderr)
    if len(kept) != len(ds.inputs):
        raise SystemExit("{}: the loader holds {} samples but get_input_sample kept {}".format(
            phase, len(ds.inputs), len(kept)))
    return kept


def check_view(view, tasks, record):
    """The view pickles' sha256 and dividers against the E2.5 record. Returns {task: {pickle_sha256, n_slots,
    dividers}}."""
    want = record["split"]["tasks"]
    out = {}
    for task in tasks:
        path = os.path.join(view, task, "pickle", "{}-dataset.pickle".format(task))
        got = sha256_file(path)
        if task not in want:
            raise SystemExit("{}: not in the E2.5 record's split".format(task))
        if got != want[task]["output_sha256"]:
            raise SystemExit("{}: view pickle sha256 {} is not the E2.5 record's {}: not E2.5's split".format(
                task, got, want[task]["output_sha256"]))
        out[task] = {"path": path, "pickle_sha256": got, "dividers": want[task]["dividers"]}
    return out


def build(protocol, view, tasks, record, data_mod, tokenizer, upstream, exclude=()):
    """The manifest (a dict) of the view's units as the upstream loader builds them, less the `exclude` ids."""
    pickles = check_view(view, tasks, record)
    dicts = []
    for task in tasks:
        with open(pickles[task]["path"], "rb") as f:
            dicts.append(pickle.load(f))
    canon = {task: canonical(d) for task, d in zip(tasks, dicts)}  # of the view as E2.5 split it, before exclusion
    excluded = exclude_units(dicts, tasks, list(exclude))
    info = {}
    for task, d in zip(tasks, dicts):
        subjects = list(d.keys())
        n = len(d[subjects[0]])  # data.py takes the count from the first subject
        train_end, dev_end = wang_dividers(n)
        div = pickles[task]["dividers"]
        if (train_end, dev_end, n) != (div["train_end"], div["dev_end"], div["n"]):
            raise SystemExit("{}: dividers {} of the view are not the E2.5 record's {}".format(
                task, (train_end, dev_end, n), div))
        info[task] = {"pickle_sha256": pickles[task]["pickle_sha256"], "n_slots": n, "subjects": subjects,
                      "slots": {"train": [0, train_end], "val": [train_end, dev_end], "test": [dev_end, n]}}

    units, possible, over, variant, keys, score = [], collections.Counter(), 0, {}, {}, {}
    for role, phase in PHASES:
        for t, s, i, content in tagged_build(data_mod, dicts, phase, tokenizer):
            task = tasks[t]
            lo, hi = info[task]["slots"][role]
            if not lo <= i < hi:
                raise SystemExit("{}: the loader put slot {} of {} in {}, outside {}..{}".format(
                    unit_id(task, i, s), i, task, phase, lo, hi))
            if len(tokenizer(content)["input_ids"]) > MAX_LEN:
                over += 1
            uid = unit_id(task, i, s)
            variant[uid] = content != canon[task][i]
            keys[uid] = loose(content)
            if variant[uid]:
                score[uid] = round(ratio(keys[uid], loose(canon[task][i])), 3)
            units.append({"id": uid, "participant": s, "role": role,
                          "label_sha256": sha256_bytes(content.encode("utf-8")),
                          "text_key_sha256": sha256_bytes(loose(content).encode("utf-8"))})
        for task, d in zip(tasks, dicts):
            lo, hi = info[task]["slots"][role]
            possible[role] += sum(1 for s in d for i in range(lo, hi) if d[s][i] is not None)

    ids = [u["id"] for u in units]
    if len(set(ids)) != len(ids):
        raise SystemExit("a unit id occurs twice: {}".format(
            [k for k, v in collections.Counter(ids).items() if v > 1][:5]))
    shared = text_shared_between_roles(units)
    fuzzy = near_between_roles(units, keys)
    if shared or fuzzy:
        print("[units-diag] " + json.dumps(overlap_report(units, variant, shared, fuzzy), separators=(",", ":")),
              flush=True)
        raise SystemExit("{} text keys are shared between roles, e.g. {}; {} label pairs in two roles match at "
                         "difflib >= {}".format(len(shared), shared[:3], len(fuzzy), FUZZY))
    # The gate's margin, for the job log only (not in the file): ids and the ratio.
    print("[units-gate] " + json.dumps(collections.OrderedDict([
        ("shared_keys", 0), ("near_pairs", 0), ("cutoff", FUZZY),
        ("closest_between_roles", closest_between_roles(units, keys))]), separators=(",", ":")), flush=True)
    role_of = {}
    for uid, (task, slot) in excluded.items():
        lo_val, lo_test = info[task]["slots"]["val"][0], info[task]["slots"]["test"][0]
        role_of[uid] = "train" if slot < lo_val else "val" if slot < lo_test else "test"

    counts = collections.OrderedDict((role, sum(u["role"] == role for u in units)) for role, _ in PHASES)
    by_task = collections.OrderedDict(
        (task, collections.OrderedDict((role, sum(u["role"] == role and u["id"].split("/")[1] == task for u in units))
                                       for role, _ in PHASES)) for task in tasks)
    return collections.OrderedDict([
        ("schema", SCHEMA),
        ("protocol", protocol),
        ("dataset", DATASET),
        ("id_format", "zuco1/<task>/<slot: four digits, the sentence index in the view's pickle>/<subject>"),
        ("roles", collections.OrderedDict(PHASES)),
        ("label", "sha256 of the UTF-8 bytes of the subject's sentence `content` at that slot of the view, unmodified"),
        ("text_key", "sha256 of split_audit.loose(content): case, accents, punctuation and spacing ignored"),
        ("source", collections.OrderedDict([
            ("view", "zuco/derived/wang_disjoint (families/reading_eeg/make_disjoint_split.py), as E2.5 used it, "
                     "less the protocol's [exclude] units: each set to None in place, so the loader skips it and the "
                     "80/10/10 cut does not move"),
            ("loader", upstream),
            ("filter", "upstream data.ZuCo_dataset(subject='ALL', eeg_type='GD', setting='unique_sent'): the units "
                       "its get_input_sample keeps"),
            ("built_by", "families/reading_eeg/dev/units.py"),
            ("tasks", info),
        ])),
        ("counts", collections.OrderedDict([
            ("units", len(units)),
            ("by_role", counts),
            ("by_task", by_task),
            ("dropped_by_loader", collections.OrderedDict((r, possible[r] - counts[r]) for r, _ in PHASES)),
            ("participants", sorted({u["participant"] for u in units})),
            ("labels_over_max_len", over),
            ("labels_not_canonical", collections.OrderedDict(
                (role, sum(variant[u["id"]] for u in units if u["role"] == role)) for role, _ in PHASES)),
            ("excluded", collections.OrderedDict(
                (role, sum(r == role for r in role_of.values())) for role, _ in PHASES)),
        ])),
        ("not_canonical_rule", "a label that is not its slot's canonical sentence (the content most subjects have "
                               "there, by which make_disjoint_split.py grouped slots); ratio = difflib ratio between "
                               "the loose forms of the label and the canonical sentence, without autojunk, the larger "
                               "of the two orders"),
        ("not_canonical", [collections.OrderedDict([("id", u["id"]), ("role", u["role"]), ("ratio", score[u["id"]])])
                           for u in units if variant[u["id"]]]),
        ("excluded", [collections.OrderedDict([("id", uid), ("role", role_of[uid])]) for uid in excluded]),
        ("units", units),
    ])


def text_shared_between_roles(units):
    roles = collections.defaultdict(set)
    for u in units:
        roles[u["text_key_sha256"]].add(u["role"])
    return sorted(k for k, r in roles.items() if len(r) > 1)


def overlap_report(units, variant, shared, fuzzy=()):
    """Ids, hashes and numbers only: per role the labels that are a subject's variant of the slot's canonical sentence,
    for each text key in two roles the units that carry it ("<id> <role> canonical|variant"), and each pair of labels
    in two roles that match at difflib >= 0.9 ("<id a>", "<id b>", ratio)."""
    keys = set(shared)
    by_key = collections.defaultdict(list)
    for u in units:
        if u["text_key_sha256"] in keys:
            by_key[u["text_key_sha256"]].append("{} {} {}".format(
                u["id"], u["role"], "variant" if variant[u["id"]] else "canonical"))
    not_canon = collections.Counter(u["role"] for u in units if variant[u["id"]])
    return collections.OrderedDict([
        ("labels_not_canonical", collections.OrderedDict((r, not_canon[r]) for r, _ in PHASES)),
        ("shared_keys", len(shared)),
        ("shared", [collections.OrderedDict([("text_key_sha256", k), ("units", by_key[k])]) for k in shared]),
        ("near_pairs", len(fuzzy)),
        ("near", [[a, b, r] for a, b, r in fuzzy]),
    ])


def render(manifest):
    """JSON text with the units, and the not-canonical and excluded entries, one per line, so that a diff shows units."""
    listed = [k for k in ("not_canonical", "excluded", "units") if k in manifest]
    head = collections.OrderedDict((k, v) for k, v in manifest.items() if k not in listed)
    text = json.dumps(head, indent=1, ensure_ascii=False)[:-2]  # without the closing "\n}"
    for k in listed:
        rows = [json.dumps(x, ensure_ascii=False, separators=(", ", ": ")) for x in manifest[k]]
        text += ",\n {}: [{}]".format(json.dumps(k), "\n  " + ",\n  ".join(rows) + "\n " if rows else "")
    return text + "\n}\n"


def log_lines(text):
    """`text` framed for a job log: its sha256 and size, gzip (no timestamp) + base64 in lines of CHUNK characters,
    then its sha256 and size again."""
    raw = text.encode("utf-8")
    b64 = base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")
    out = ["[manifest-begin] {} {}".format(sha256_bytes(raw), len(raw))]
    out += ["[manifest] " + b64[k:k + CHUNK] for k in range(0, len(b64), CHUNK)]
    out.append("[manifest-sha256] {} {}".format(sha256_bytes(raw), len(raw)))
    return out


def job_commit():
    """The commit of this checkout: the COMMIT file an Azure ML code snapshot carries (scripts/azure/submit.sh), else
    git's HEAD, else "unknown"."""
    path = os.path.join(REPO, "COMMIT")
    if os.path.isfile(path):
        with open(path) as f:
            return f.read().strip()
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], check=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, universal_newlines=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def built_by_path(out):
    return out + ".built-by"


def emit(path, expect_commit=None):
    """The lines that hand `path` over in a job log: "[manifest-built-by] <commit> <units.py sha256>", then log_lines.
    With `expect_commit`, SystemExit unless the file was built by that commit and by this units.py: a stage skipped as
    done on a restored job state would otherwise hand over an earlier job's file."""
    side = built_by_path(path)
    if not os.path.isfile(side):
        raise SystemExit("{}: no {} next to it, so the commit that built it is unknown".format(path, side))
    with open(side, encoding="utf-8") as f:
        built = json.load(f)
    if expect_commit is not None:
        here = sha256_file(os.path.abspath(__file__))
        if built.get("commit") != expect_commit:
            raise SystemExit("{} was built by commit {}, not this job's {}: an earlier job's file, restored with its "
                             "state. Submit under a new state name (zuco-units-<short sha>).".format(
                                 path, built.get("commit"), expect_commit))
        if built.get("units_py_sha256") != here:
            raise SystemExit("{} was built by a units.py with sha256 {}, not this one's {}".format(
                path, built.get("units_py_sha256"), here))
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return ["[manifest-built-by] {} {}".format(built.get("commit"), built.get("units_py_sha256"))] + log_lines(text)


CHUNK_LINE = re.compile(r"\[manifest\] ([A-Za-z0-9+/=]+)\s*$")
SHA_LINE = re.compile(r"\[manifest-sha256\] ([0-9a-f]{64}) (\d+)\s*$")
BEGIN_LINE = re.compile(r"\[manifest-begin\] ([0-9a-f]{64}) (\d+)\s*$")
BUILT_LINE = re.compile(r"\[manifest-built-by\] (\S+) (\S+)\s*$")


def log_copies(lines):
    """Every intact copy of the manifest in a job log: [(raw bytes, built_by)], where built_by is (commit, units.py
    sha256) from the "[manifest-built-by] " line before the copy, or None.

    The markers are found anywhere in a line, since `synaptext pipeline` and the job log put their own prefix before each
    line. A copy runs from "[manifest-begin] <sha256> <bytes>" to "[manifest-sha256] <sha256> <bytes>": both lines must
    name the same file, and the lines between must decode to it. A begin line drops whatever a copy cut off before it
    left, so a copy cut off by a preempted attempt does not spoil the next one; cut-off copies are counted on stderr.
    A log with no begin line at all (printed before the begin line existed) is read as before: each sha256 line
    closes the lines before it. SystemExit when a copy that ends does not check out, or the log holds no intact copy."""
    framed = any(BEGIN_LINE.search(l) for l in lines)
    copies, chunks, begin, built_by, cut = [], [], None, None, 0
    for n, line in enumerate(lines, 1):
        m = BUILT_LINE.search(line)
        if m:
            built_by = (m.group(1), m.group(2))
            continue
        m = BEGIN_LINE.search(line)
        if m:
            if begin is not None or chunks:
                cut += 1
            chunks, begin = [], (m.group(1), int(m.group(2)))
            continue
        m = CHUNK_LINE.search(line)
        if m:
            chunks.append(m.group(1))
            continue
        m = SHA_LINE.search(line)
        if not m:
            continue
        end = (m.group(1), int(m.group(2)))
        if framed and begin is None:
            raise SystemExit("log line {}: a manifest sha256 line with no begin line before it".format(n))
        if begin is not None and begin != end:
            raise SystemExit("log line {}: the copy began as {} ({} bytes) and ends as {} ({} bytes)".format(
                n, begin[0], begin[1], end[0], end[1]))
        if not chunks:
            raise SystemExit("log line {}: a manifest sha256 line with no manifest lines before it".format(n))
        try:
            raw = gzip.decompress(base64.b64decode("".join(chunks), validate=True))
        except (ValueError, OSError, EOFError, zlib.error) as e:
            raise SystemExit("log line {}: the manifest lines before it do not decode ({})".format(n, e))
        if sha256_bytes(raw) != end[0] or len(raw) != end[1]:
            raise SystemExit("log line {}: the manifest decodes to {} bytes, sha256 {}; the log says {} bytes, "
                             "{}".format(n, len(raw), sha256_bytes(raw), end[1], end[0]))
        copies.append((raw, built_by))
        chunks, begin, built_by = [], None, None
    if begin is not None or chunks:
        cut += 1
    if cut:
        print("[units] {} cut-off manifest copies in the log were skipped".format(cut), file=sys.stderr)
    if not copies:
        raise SystemExit("no intact manifest in the log ({} cut off)".format(cut))
    return copies


def from_log_lines(lines):
    """The manifest text from a job log (log_copies); SystemExit when its intact copies are not all the same file."""
    copies = log_copies(lines)
    files = {raw for raw, _ in copies}
    if len(files) > 1:
        raise SystemExit("the log holds {} different manifests".format(len(files)))
    return copies[0][0].decode("utf-8")


def upstream_identity(src):
    def git(*a):
        return subprocess.run(["git", "-C", src] + list(a), check=True, stdout=subprocess.PIPE,
                              universal_newlines=True).stdout.strip()
    url = git("config", "--get", "remote.origin.url")
    repo = url.rstrip("/").split("github.com/")[-1].split("github.com:")[-1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit("{}: the upstream clone has local edits; the manifest needs the pristine loader".format(src))
    return collections.OrderedDict([("repo", repo), ("commit", git("rev-parse", "HEAD")),
                                    ("tree", git("rev-parse", "HEAD^{tree}"))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--view", help="root of the view: <task>/pickle/<task>-dataset.pickle")
    ap.add_argument("--upstream", help="pristine clone of MikeWangWZHL/EEG-To-Text")
    ap.add_argument("--e25-record")
    ap.add_argument("--protocol", help="its [exclude] units are read from pipeline/protocols/<protocol>.toml")
    ap.add_argument("--out", help="the manifest file to write")
    ap.add_argument("--emit", metavar="FILE", help="print FILE to stdout, framed for a job log; nothing else")
    ap.add_argument("--expect-commit", help="with --emit: refuse unless FILE.built-by names this commit and this "
                                            "units.py")
    ap.add_argument("--from-log", metavar="LOG", help="write the manifest a job log carries to --out; nothing else")
    args = ap.parse_args()
    if args.emit:
        for line in emit(args.emit, args.expect_commit):
            print(line)
        sys.stdout.flush()
        return
    if args.from_log:
        if not args.out:
            ap.error("--from-log needs --out")
        with open(args.from_log, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        text = from_log_lines(lines)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        built = sorted({b for _, b in log_copies(lines) if b})
        print(json.dumps({"out": args.out, "sha256": sha256_bytes(text.encode("utf-8")),
                          "bytes": len(text.encode("utf-8")), "built_by": [list(b) for b in built]}))
        return
    missing = [k for k in ("view", "upstream", "e25_record", "protocol", "out") if not getattr(args, k)]
    if missing:
        ap.error("building a manifest needs --" + ", --".join(m.replace("_", "-") for m in missing))

    with open(args.e25_record) as f:
        record = json.load(f)
    upstream = upstream_identity(args.upstream)
    sys.path.insert(0, args.upstream)
    import data as data_mod  # upstream data.py, unmodified
    from transformers import BartTokenizer
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large")

    exclude = exclusions(os.path.join(REPO, "pipeline", "protocols", args.protocol + ".toml"))
    manifest = build(args.protocol, args.view, TASKS, record, data_mod, tokenizer, upstream, exclude)
    text = render(manifest)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(args.out + ".tmp", args.out)
    built = collections.OrderedDict([("commit", job_commit()),
                                     ("units_py_sha256", sha256_file(os.path.abspath(__file__)))])
    with open(built_by_path(args.out) + ".tmp", "w", encoding="utf-8") as f:
        json.dump(built, f)
    os.replace(built_by_path(args.out) + ".tmp", built_by_path(args.out))
    c = manifest["counts"]
    print(json.dumps({"out": args.out, "sha256": sha256_bytes(text.encode("utf-8")), "units": c["units"],
                      "by_role": c["by_role"], "dropped_by_loader": c["dropped_by_loader"],
                      "excluded": c["excluded"], "labels_not_canonical": c["labels_not_canonical"],
                      "not_canonical": manifest["not_canonical"],
                      "labels_over_max_len": c["labels_over_max_len"], "loader": upstream, "built_by": built}),
          flush=True)


if __name__ == "__main__":
    main()
