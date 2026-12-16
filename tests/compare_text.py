"""E2.5-shaped decoded text for the bench compare tests; stdlib only, Python 3.8 compatible.

ZuCo's licence is unverified (docs/design/dev-layer.md, decision 3), so no ZuCo sentence is committed. The references below
are invented, written in the style of ZuCo's material (movie-review sentences and biographical sentences, punctuation
attached to words, numbers, quotes, hyphens, possessives). The hypotheses imitate what Wang's BART decoder emits on
the sentence-disjoint split: frequent-word salads, partial copies, a repeated token, an empty string, hypotheses
shorter and longer than the reference. Teacher-forced cells copy much more of the reference, as in E2.5.

pairs(...) yields one row per (unit, seed, cell), in the layout of a sidecar row without scores:
{"id", "participant", "seed", "cell", "hyp", "ref"}.
"""
import random

REFERENCES = [
    "The film's pacing drags in the middle, but the final act is worth the wait.",
    "He was born in 1932 in a small town near the coast and studied law in Boston.",
    "A clever, warm-hearted comedy that never talks down to its young audience.",
    "She served two terms as mayor before she was elected to the state senate in 1978.",
    "The plot is thin, the jokes are stale, and the ending arrives far too late.",
    "After the war he returned to teaching and wrote three books on local history.",
    "It's a beautifully shot movie with a story that simply doesn't hold together.",
    "Her first novel, published in 1961, sold more than a million copies.",
    "The cast does what it can with a script that wants to be both satire and drama.",
    "He married his second wife in 1950; they had four children.",
    "An uneven but often moving portrait of a family coming apart.",
    "The company was founded in 1887 and moved its headquarters to Chicago in 1902.",
    "Every scene feels rehearsed, and the actors seem as bored as we are.",
    "She was the first woman to receive the award, which she accepted in 1969.",
    "This is the rare sequel that improves on the original in almost every way.",
    "He later became a professor of physics at a university in the Midwest.",
    "The soundtrack is lovely, but it can't rescue a film this long-winded.",
    "During the 1930s she worked as a journalist in Paris and Berlin.",
    "A smart, self-aware thriller that keeps you guessing until the last minute.",
    "He died in 1994 at the age of 81, after a long illness.",
    "The director seems more interested in the scenery than in the characters.",
    "His brother was a well-known painter whose work hangs in several museums.",
    "What starts as a road movie turns into something stranger and much sadder.",
    "She graduated from college in 1955 and joined the foreign service a year later.",
    "The dialogue is sharp, the timing is perfect, and the star is a revelation.",
    "In 1971 he was appointed ambassador, a post he held for six years.",
    "It's hard to care about characters who never seem to care about each other.",
    "The band released its first album in 1966 and toured Europe the following spring.",
    "A gentle, funny film about growing old without growing up.",
    "He is best known for his role in the long-running television series.",
]
FREQUENT = ["the", "The", "a", "of", "and", "was", "in", "to", "his", "her", "is", "film", "He", "She", "movie",
            "an", "for", "with", "as", "by", "that", "it", "was", "born", "in", "and", "the", "of", ".", "film."]
CELLS = ("ar_eeg", "ar_noise", "ar_zero", "ar_shuffled", "tf_eeg", "tf_noise", "tf_zero", "tf_shuffled")
SEEDS = (312, 1312, 2312)


def hypothesis(rng, ref, keep):
    """A decoder-like output for ref: each reference word kept with probability `keep`, otherwise a frequent word,
    with the occasional degenerate output."""
    words = ref.split()
    r = rng.random()
    if r < 0.03:
        return ""
    if r < 0.06:
        return " ".join(["the"] * rng.randint(3, 12))
    if r < 0.25:
        n = max(1, len(words) + rng.randint(-6, 4))
        return " ".join(rng.choice(FREQUENT) for _ in range(n))
    out = [w if rng.random() < keep else rng.choice(FREQUENT) for w in words]
    if rng.random() < 0.3:
        out = out[:max(1, len(out) - rng.randint(1, 5))]
    elif rng.random() < 0.3:
        out = out + [rng.choice(FREQUENT) for _ in range(rng.randint(1, 8))]
    return " ".join(out)


def pairs(participants=("ZAB", "ZDM", "ZGW", "ZJM"), seeds=SEEDS, cells=CELLS, n_refs=None, seed=0, keep=None):
    """One row per (unit, seed, cell). keep: cell -> share of reference words a hypothesis keeps (default: 0.15 under
    autoregressive decoding, 0.55 teacher-forced)."""
    refs = REFERENCES[:n_refs] if n_refs else REFERENCES
    keep = dict(keep or {})
    rows = []
    for c in cells:
        k = keep.get(c, 0.55 if c.startswith("tf_") else 0.15)
        for s in seeds:
            rng = random.Random("{}/{}/{}".format(seed, c, s))
            for p in participants:
                for j, ref in enumerate(refs):
                    rows.append({"id": "zuco1/task1-SR/{:04d}/{}".format(j, p), "participant": p, "seed": s,
                                 "cell": c, "hyp": hypothesis(rng, ref, k), "ref": ref})
    return rows
