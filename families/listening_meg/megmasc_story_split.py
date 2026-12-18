"""MEG-MASC story split for open-vocabulary decoding (E4.13-E4.15, families/listening_meg/SPEC.md "Open-vocabulary
decoding on the MAD story split"): the split manifest and its text-overlap check, built from the dataset's own
events files before any model is trained.

The split is MAD's (Yang et al., arXiv 2406.01512v2, section 4.1, p.2), set by OpenUploading/Synaptext#27 part 4:
train on "easy_money" and "the_black_willow", validate on "lw1", test on "cable_spool_fort". Each MEG-MASC recording
holds one story; the README of OSF project ag3kj maps the BIDS task to the story (task-0 lw1, task-1
cable_spool_fort, task-2 easy_money, task-3 the_black_willow), and every recording's events must agree with it.
Every participant heard every story, so the held-out unit is the story (its text and its recordings), not the
participant: the same 27 participants are in every partition.

What the manifest records, from the word events of every recording (`kind` == "word" in `trial_type`):
  per story     its task, its recordings, its sequences (MEG-MASC's `sequence_id`) by condition (natural sentences
                and the inserted word lists), words, word types; all recordings of a story must carry the same word
                sequence (one synthesised audio per story), else the manifest stops, naming the recordings;
  overlap       for every pair of partitions: sequences whose normalised text is identical, word types shared (with
                the share of the later partition's types), and shared word n-grams (n = 4 and 8) inside natural
                sentences. The word lists repeat the content words of the preceding story text by design (MEG-MASC
                README), so they are counted apart.

`split_jsonl` cuts a method's own sample list (NeuSpeech's and MAD's `info.jsonl`, one JSON object per line with a
`story` field) into train / val / test by this split, the rule of MAD's process_dataset/filter_story_jsonl.py with
hold_out_story = cable_spool_fort and val_story = lw1. Beam + fill reads the split from its own
`gwilliams2022_yang` configuration (tasks 2, 3 / 0 / 1), which `check_task_split` compares with this one.

    python -m families.listening_meg.megmasc_story_split manifest --download <gwilliams2022/download> --out <json>
    python -m families.listening_meg.megmasc_story_split split-jsonl --jsonl <info.jsonl> --out <dir>
CPU only, reads text files; no model, no network.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SPLIT = {"train": ("easy_money", "the_black_willow"), "val": ("lw1",), "test": ("cable_spool_fort",)}
TASK_OF_STORY = {"lw1": 0, "cable_spool_fort": 1, "easy_money": 2, "the_black_willow": 3}   # OSF ag3kj README.txt
STORY_OF_TASK = {t: s for s, t in TASK_OF_STORY.items()}
ROLE_OF_STORY = {s: role for role, stories in SPLIT.items() for s in stories}
NGRAMS = (4, 8)
# Beam + fill's `gwilliams2022_yang` configuration (unlocking-b2t data/dataset_configs.yaml at 175d8a7): BIDS tasks.
UB2T_YANG_TASKS = {"train": ("2", "3"), "val": ("0",), "test": ("1",)}


def norm_story(name: str) -> str:
    """MEG-MASC spells the stories with mixed case in places (README: 'The_Black_Widow'; events: 'The_Black_Willow')."""
    s = str(name).strip().lower().replace(" ", "_")
    return "the_black_willow" if s in ("the_black_widow", "the_black_willow") else s


def tokens(text: str) -> list[str]:
    """The bench's one word tokenizer for this experiment (openvocab_scores.tokens): NFKC, lower case, every
    character that is not a letter, digit or apostrophe becomes a space, then whitespace split."""
    t = unicodedata.normalize("NFKC", str(text)).lower().replace("’", "'")
    t = re.sub(r"[^\w']+|_", " ", t)
    return [w.strip("'") for w in t.split() if w.strip("'")]


def parse_trial_type(cell: str) -> dict:
    """One `trial_type` cell of a MEG-MASC events.tsv: a Python dict literal. Never eval()."""
    try:
        d = ast.literal_eval(cell)
    except (ValueError, SyntaxError) as e:
        raise ValueError(f"trial_type is not a dict literal: {cell[:80]!r}") from e
    if not isinstance(d, dict):
        raise ValueError(f"trial_type is not a dict: {cell[:80]!r}")
    return d


def read_events(path: Path) -> list[dict]:
    """The word events of one recording, in file order: story, condition, sequence id, word, onset."""
    # MEG-MASC's events files on OSF begin with a UTF-8 byte order mark; utf-8-sig drops it from the first column name
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    head = lines[0].split("\t")
    if "trial_type" not in head or "onset" not in head:
        raise ValueError(f"{path}: no trial_type / onset column")
    it, io = head.index("trial_type"), head.index("onset")
    out = []
    for ln in lines[1:]:
        cols = ln.split("\t")
        if len(cols) <= max(it, io):
            continue
        tt = parse_trial_type(cols[it])
        if tt.get("kind") != "word":
            continue
        out.append({"story": norm_story(tt.get("story", "")), "condition": str(tt.get("condition", "unknown")),
                    "sequence_id": tt.get("sequence_id"), "word": str(tt.get("word", "")),
                    "onset": float(cols[io])})
    return out


def recording_key(path: Path) -> tuple[str, str, int]:
    """sub-01_ses-0_task-2_events.tsv -> ("01", "0", 2)."""
    m = re.search(r"sub-(\w+?)_ses-(\w+?)_task-(\d+)_events\.tsv$", Path(path).name)
    if not m:
        raise ValueError(f"not a MEG-MASC events file name: {path}")
    return m.group(1), m.group(2), int(m.group(3))


def sequences(words: list[dict]) -> list[dict]:
    """Group a recording's word events by MEG-MASC sequence id, in order of first appearance."""
    seqs: dict = {}
    for w in words:
        k = (w["condition"], w["sequence_id"])
        seqs.setdefault(k, {"condition": w["condition"], "sequence_id": w["sequence_id"], "words": []})
        seqs[k]["words"].append(w["word"])
    return list(seqs.values())


def ngrams(toks: list[str], n: int) -> set:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def story_text(seqs: list[dict]) -> dict:
    """Normalised texts, word types and n-grams of one story, split by condition."""
    sent = [" ".join(tokens(" ".join(s["words"]))) for s in seqs if s["condition"] != "word_list"]
    wl = [" ".join(tokens(" ".join(s["words"]))) for s in seqs if s["condition"] == "word_list"]
    sent_toks = [t.split() for t in sent if t]
    return {
        "sentences": [t for t in sent if t], "word_lists": [t for t in wl if t],
        "types": {w for t in sent + wl for w in t.split()},
        "sentence_types": {w for t in sent_toks for w in t},
        "ngrams": {n: set().union(*(ngrams(t, n) for t in sent_toks)) if sent_toks else set() for n in NGRAMS},
        "n_words_sentences": sum(len(t) for t in sent_toks),
        "n_words_word_lists": sum(len(t.split()) for t in wl if t),
    }


def merge_role(texts: list[dict]) -> dict:
    return {"sentences": [s for t in texts for s in t["sentences"]],
            "word_lists": [s for t in texts for s in t["word_lists"]],
            "types": set().union(*(t["types"] for t in texts)) if texts else set(),
            "sentence_types": set().union(*(t["sentence_types"] for t in texts)) if texts else set(),
            "ngrams": {n: set().union(*(t["ngrams"][n] for t in texts)) if texts else set() for n in NGRAMS}}


def overlap(a: dict, b: dict) -> dict:
    """Text shared by partition a (earlier: train) and b (later: val or test). Fractions are of b's units."""
    sa, sb = set(a["sentences"]), set(b["sentences"])
    shared_sent = sorted(sa & sb)
    shared_types = a["types"] & b["types"]
    shared_stypes = a["sentence_types"] & b["sentence_types"]
    wl_in_a = sorted(set(b["word_lists"]) & (set(a["word_lists"]) | sa))
    return {
        "identical_sentences": len(shared_sent), "identical_sentences_examples": shared_sent[:10],
        "sentences_in_later": len(sb),
        "identical_word_lists": len(wl_in_a),
        "shared_word_types": len(shared_types), "word_types_in_later": len(b["types"]),
        "shared_word_types_share": len(shared_types) / len(b["types"]) if b["types"] else 0.0,
        "shared_sentence_word_types": len(shared_stypes),
        "sentence_word_types_in_later": len(b["sentence_types"]),
        "shared_sentence_word_types_share": (len(shared_stypes) / len(b["sentence_types"])
                                             if b["sentence_types"] else 0.0),
        **{f"shared_{n}grams": len(a["ngrams"][n] & b["ngrams"][n]) for n in NGRAMS},
        **{f"{n}grams_in_later": len(b["ngrams"][n]) for n in NGRAMS},
        **{f"shared_{n}grams_examples": [" ".join(g) for g in sorted(a["ngrams"][n] & b["ngrams"][n])[:5]]
           for n in NGRAMS},
    }


def build_manifest(events_files: list[Path]) -> dict:
    """The split manifest from every recording's events file. Raises when a recording's task and story disagree
    with the README's mapping, or when a story's recordings carry different word sequences."""
    per_story_rec: dict = defaultdict(list)
    seq_by_story: dict = {}
    differing: dict = defaultdict(list)
    for f in sorted(events_files, key=lambda p: Path(p).name):
        sub, ses, task = recording_key(f)
        words = read_events(f)
        if not words:
            raise ValueError(f"{f}: no word events")
        stories = {w["story"] for w in words}
        if len(stories) != 1:
            raise ValueError(f"{f}: word events of several stories {sorted(stories)}")
        story = stories.pop()
        if TASK_OF_STORY.get(story) != task:
            raise ValueError(f"{f}: task {task} holds story {story!r}; the README maps task {task} to "
                             f"{STORY_OF_TASK.get(task)!r}")
        per_story_rec[story].append({"subject": sub, "session": ses, "task": task, "n_words": len(words),
                                     "file": Path(f).name})
        seqs = sequences(words)
        sig = [(s["condition"], tuple(tokens(" ".join(s["words"])))) for s in seqs]
        if story not in seq_by_story:
            seq_by_story[story] = (seqs, sig, Path(f).name)
        elif sig != seq_by_story[story][1]:
            differing[story].append(Path(f).name)
    if differing:
        # One synthesised audio per story: all its recordings carry one word sequence (compared on tokens()). File
        # names only, so that no word of the stimulus text reaches a job log.
        raise ValueError("; ".join(f"story {s!r}: {', '.join(differing[s])} carry another word sequence than "
                                   f"{seq_by_story[s][2]}, the recording the story's text is taken from"
                                   for s in sorted(differing)))
    missing = sorted(set(TASK_OF_STORY) - set(per_story_rec))
    if missing:
        raise ValueError(f"no recording of {missing}")
    texts = {s: story_text(seq_by_story[s][0]) for s in TASK_OF_STORY}
    stories = {}
    for s in sorted(TASK_OF_STORY, key=TASK_OF_STORY.get):
        seqs = seq_by_story[s][0]
        cond = Counter(q["condition"] for q in seqs)
        stories[s] = {
            "task": TASK_OF_STORY[s], "role": ROLE_OF_STORY[s], "n_recordings": len(per_story_rec[s]),
            "subjects": sorted({r["subject"] for r in per_story_rec[s]}),
            "recordings": per_story_rec[s], "text_from": seq_by_story[s][2],
            "sequences_by_condition": dict(sorted(cond.items())),
            "n_words_sentences": texts[s]["n_words_sentences"], "n_words_word_lists": texts[s]["n_words_word_lists"],
            "n_unique_sentences": len(set(texts[s]["sentences"])), "n_word_types": len(texts[s]["types"]),
            # always empty (a difference stops above); kept so that a rerun's manifest body, and the manifest_sha256
            # the records hold, stay the same
            "recordings_with_another_word_sequence": [],
        }
    roles = {r: merge_role([texts[s] for s in SPLIT[r]]) for r in SPLIT}
    ov = {"train_vs_val": overlap(roles["train"], roles["val"]),
          "train_vs_test": overlap(roles["train"], roles["test"]),
          "val_vs_test": overlap(roles["val"], roles["test"]),
          "train_and_val_vs_test": overlap(merge_role([roles["train"], roles["val"]]), roles["test"])}
    body = {"split": {r: list(v) for r, v in SPLIT.items()}, "task_of_story": TASK_OF_STORY,
            "source": "MAD story split (Yang et al., arXiv 2406.01512v2, section 4.1, p.2); OpenUploading/Synaptext#27",
            "held_out_unit": "story (its text and all its recordings); the same participants in every partition",
            "stories": stories, "overlap": ov,
            "tokenizer": "families/listening_meg/megmasc_story_split.tokens (= openvocab_scores.tokens)",
            "n_events_files": len(events_files),
            # word types of the training stories (sentences and word lists): the out-of-vocabulary count "under the
            # training split" in each method's record
            "train_word_types": sorted(roles["train"]["types"])}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def check_task_split(tasks: dict = UB2T_YANG_TASKS) -> None:
    """Beam + fill's own task lists name the same stories per partition as SPLIT (else SystemExit)."""
    got = {r: tuple(sorted(STORY_OF_TASK[int(t)] for t in ts)) for r, ts in tasks.items()}
    want = {r: tuple(sorted(v)) for r, v in SPLIT.items()}
    if got != want:
        raise SystemExit(f"task split {got} is not the MAD story split {want}")


def split_rows(rows: list[dict]) -> dict:
    """Rows with a `story` field -> {role: rows}, MAD's filter_story_jsonl rule. Refuses a row of an unknown story."""
    out: dict = {r: [] for r in SPLIT}
    for i, row in enumerate(rows):
        s = norm_story(row.get("story", ""))
        if s not in ROLE_OF_STORY:
            raise ValueError(f"row {i}: story {row.get('story')!r} is none of {sorted(ROLE_OF_STORY)}")
        out[ROLE_OF_STORY[s]].append(row)
    return out


def split_jsonl(jsonl: Path, out_dir: Path) -> dict:
    rows = [json.loads(ln) for ln in Path(jsonl).read_text().splitlines() if ln.strip()]
    parts = split_rows(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for role, rs in parts.items():
        (out_dir / f"{role}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
        counts[role] = {"rows": len(rs), "stories": sorted({norm_story(r["story"]) for r in rs})}
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--download", required=True, type=Path, help="the BIDS root (gwilliams2022/download)")
    m.add_argument("--out", required=True, type=Path)
    j = sub.add_parser("split-jsonl")
    j.add_argument("--jsonl", required=True, type=Path)
    j.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "manifest":
        files = sorted(a.download.glob("sub-*/ses-*/meg/sub-*_ses-*_task-*_events.tsv"))
        if not files:
            raise SystemExit(f"no events files under {a.download}")
        check_task_split()
        man = build_manifest(files)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(man, indent=1, sort_keys=True))
        t = man["overlap"]["train_and_val_vs_test"]
        print(f"[megmasc-split] {len(files)} recordings; test sentences identical to train/val: "
              f"{t['identical_sentences']} of {t['sentences_in_later']}; shared word types "
              f"{t['shared_word_types']} of {t['word_types_in_later']}; shared 8-grams {t['shared_8grams']}; "
              f"sha256 {man['sha256'][:12]}", flush=True)
    else:
        print(json.dumps(split_jsonl(a.jsonl, a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
