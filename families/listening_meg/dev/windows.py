"""LibriBrain speech windows as the dev layer's units (M4a; docs/design/dev-layer.md section 6, M4a).

Upstream's speech detection (libribrain-experiments@08e4d8f, `libribrain_speech_simplified` on frozen-pnpl@dc85ce0)
cuts each run into consecutive, non-overlapping 0.5 s windows (tmin 0, tmax 0.5) and labels a window with the
speech/silence label of its middle sample. A window is one sample of the classifier. Its id here is
`<subject>/<session>/<task>/<run>/<index>`, the index counting the run's windows from 0 in upstream's order.

The comparison unit is a block of BLOCK consecutive windows of one run (10 s): labels and predictions are
autocorrelated over a few windows, so `synaptext compare`'s swap test exchanges whole blocks between the arms. A block's
statistics are its windows' sums (synaptext/unit_stats.py `f1_binary`, `balanced_accuracy`), so the metric over any set
of blocks equals the metric over their windows.

The split manifest (schema synaptext.split_manifest/1, the format `synaptext check` validates) has one task, TASK, whose slots run
through the roles in order: one unit per training run (89 runs in E4.1's split), then one per block of the val run,
then one per block of the test run. A unit's id is `libribrain/sherlock/<slot>/<subject>`; its `run` and `windows`
fields say which run and which windows [first, end) it holds. Its text key is its chapter (`<task>/ses-<session>`),
so the manifest check refuses a chapter in two roles.

Stdlib only: the core env (driver, scorer, tests) and the LibriBrain env (manifest and label builder) both import it.
"""
import hashlib
import json

DATASET = "libribrain"
TASK = "sherlock"
BLOCK = 20                      # windows per comparison unit: 20 x 0.5 s = 10 s
SCHEMA = "synaptext.split_manifest/1"
ROLES = ("train", "val", "test")
# protocol role -> the partition of upstream's config (data.datasets.<partition>)
ROLE_PARTITIONS = {"train": "train", "val": "val", "test": "test"}


def run_name(key):
    """`<subject>/<session>/<task>/<run>` of a run key [subject, session, task, run] (upstream's order)."""
    subject, session, task, run = (str(x) for x in key)
    return f"{subject}/{session}/{task}/{run}"


def window_id(key, index):
    return f"{run_name(key)}/{index:05d}"


def blocks(n, size=BLOCK):
    """[first, end) of each block of `size` consecutive windows of a run of n windows; the last may be shorter."""
    if n < 1:
        raise ValueError("a run without windows")
    return [(lo, min(lo + size, n)) for lo in range(0, n, size)]


def labels_sha256(labels):
    """sha256 of a sequence of 0/1 labels written as one string of digits."""
    return hashlib.sha256("".join(str(int(x)) for x in labels).encode()).hexdigest()


def chapter_key(key):
    """The text key of a run: its chapter, `<task>/ses-<session>` (a session is one chapter of the book)."""
    _, session, task, _ = (str(x) for x in key)
    return hashlib.sha256(f"{task}/ses-{session}".encode()).hexdigest()


def build_manifest(protocol, runs, labels):
    """The split manifest. `runs`: role -> run keys in loader order; `labels`: run name -> its windows' labels."""
    for role in ROLES:   # every refusal comes before any unit is built
        if not runs.get(role):
            raise ValueError(f"role {role} has no run")
        missing = [run_name(k) for k in runs[role] if run_name(k) not in labels]
        if missing:
            raise ValueError(f"role {role}: run {missing[0]} has no window labels ({len(missing)} such runs)")
    units, slots, slot = [], {}, 0
    for role in ROLES:
        first = slot
        for key in runs[role]:
            lab = labels[run_name(key)]
            parts = [(0, len(lab))] if role == "train" else blocks(len(lab))
            for a, b in parts:
                units.append({"id": f"{DATASET}/{TASK}/{slot:04d}/{key[0]}", "participant": str(key[0]),
                              "role": role, "label_sha256": labels_sha256(lab[a:b]),
                              "text_key_sha256": chapter_key(key), "run": [str(x) for x in key], "windows": [a, b]})
                slot += 1
        slots[role] = [first, slot]
    if slot > 10000:
        raise ValueError(f"{slot} units: a slot has four digits")
    by_role = {r: sum(u["role"] == r for u in units) for r in ROLES}
    return {"schema": SCHEMA, "protocol": protocol, "dataset": DATASET, "roles": dict(ROLE_PARTITIONS),
            "source": {"tasks": {TASK: {"n_slots": slot, "slots": slots}}},
            "counts": {"units": len(units), "by_role": by_role, "by_task": {TASK: dict(by_role)},
                       "excluded": {r: 0 for r in ROLES}},
            "excluded": [], "units": units}


def role_units(manifest, role):
    """The manifest's units of one role, in slot order."""
    return [u for u in manifest["units"] if u["role"] == role]


def role_windows(manifest, role):
    """Window ids of a val or test role, in order, from its blocks."""
    out = []
    for u in role_units(manifest, role):
        a, b = u["windows"]
        out.extend(window_id(u["run"], i) for i in range(a, b))
    return out


def canonical(obj):
    """The bytes a sha256 of a JSON document is taken over: sorted keys, no spaces."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
