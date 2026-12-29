"""E4.5, brainmagick side: segment retrieval scored again from the probabilities scripts/run_eval_probs.py saved, with no
model and no GPU (a recompute from saved outputs).

run_eval_probs.py saves probs_segment.pth: one row per test sample, one column per unique test segment (the candidate
set; 1,428 segments in our E4.4 split), each row the CLIP probabilities of that sample's brain estimate over the
candidates. A sample is a hit at k when its true segment is among the k most probable candidates. From those rows:

  full set     top-1 / top-10 over every sample and every candidate, and a test-time permutation null: the true
               segments shuffled across the samples (the brain estimate / segment pairing broken) n_perm times.
  size sweep   for each candidate-set size N (families/listening_meg/SPEC.md section 4: the test candidates subsampled,
               plus the true segment; 100 draws): each draw shuffles the candidates once (order pi); a sample whose
               true segment is among pi's first N is ranked among those N, any other sample among pi's first N - 1
               and its true segment. Either way a sample meets its true segment and N - 1 other candidates drawn
               uniformly, and every sample counts in every draw. Reported: the mean and SD over draws of top-1 /
               top-10, chance k / N, and per draw one permutation of the true segments across the samples, scored the
               same way (the null mean over draws, and a paired p: 1 + the draws whose permuted score reaches the
               observed one, over 1 + draws). N equal to the full set is the full set.
  per group    the full-set scores of the samples of each group (a participant, or a set of them), each group with
               its own n_perm permutations inside it.

Ties: when candidates have exactly the probability of the true one, the hit is scored as its expectation under a
random order of the tied candidates (min(1, max(0, (k - above) / tied)), `tied` counting the true one). Without ties
this is upstream's top-k accuracy exactly; `tied_samples` says how many samples had a tie. torch.topk breaks ties in
its own order, so the full-set top-k may differ from acc.csv by at most the share of tied samples.

Python 3.8 compatible and numpy only: bm_launch.py (envs/listening_meg_bm, Python 3.8) loads the saved tensors and
calls these functions; the tests run them in the core env.
"""
import numpy as np

KS = (1, 10)
CHUNK = 4096


def counts(probs, rows, cols, thr):
    """For each sample rows[i]: how many of the candidate columns `cols` (None: all) have a probability above thr[i]
    and how many have exactly thr[i]. In row chunks, so a large set never makes a full boolean copy."""
    above = np.empty(len(rows), np.int64)
    tied = np.empty(len(rows), np.int64)
    for a in range(0, len(rows), CHUNK):
        sub = probs[rows[a:a + CHUNK]]
        if cols is not None:
            sub = sub[:, cols]
        t = thr[a:a + CHUNK, None]
        above[a:a + CHUNK] = (sub > t).sum(1)
        tied[a:a + CHUNK] = (sub == t).sum(1)
    return above, tied


def hit_rate(above, tied, k):
    """Expected top-k hits per sample; `tied` counts the true candidate itself (>= 1)."""
    return np.clip((k - above) / np.maximum(tied, 1), 0.0, 1.0)


def score(probs, rows, cols, target_cols, ks=KS):
    """{k: top-k accuracy} of samples `rows` whose true segments are the columns target_cols, ranked among `cols`
    (None: all), and the number of samples with a tie at their true candidate's probability."""
    thr = probs[rows, target_cols]
    above, tied = counts(probs, rows, cols, thr)
    return {k: float(hit_rate(above, tied, k).mean()) for k in ks}, int((tied > 1).sum())


def score_sets(probs, target_cols, first, rest, ks=KS):
    """Every sample against N candidates: `first` (N columns) when its true column is among them, else `rest` (N - 1
    columns, none of them its true one) and its true column. Returns ({k: top-k accuracy}, tied samples)."""
    rows = np.arange(len(target_cols))
    thr = probs[rows, target_cols]
    inside = np.isin(target_cols, first)
    above = np.empty(len(rows), np.int64)
    tied = np.empty(len(rows), np.int64)
    above[inside], tied[inside] = counts(probs, rows[inside], first, thr[inside])
    a, t = counts(probs, rows[~inside], rest, thr[~inside])
    above[~inside], tied[~inside] = a, t + 1          # `rest` lacks the true column: it ties with itself
    return {k: float(hit_rate(above, tied, k).mean()) for k in ks}, int((tied > 1).sum())


def permutation_null(probs, rows, cols, target_cols, observed, n_perm, rng, ks=KS):
    """The true segments shuffled across `rows`, n_perm times: null mean, max and p ((1 + #null >= observed) /
    (1 + n_perm)) for each k."""
    nulls = {k: [] for k in ks}
    for _ in range(n_perm):
        s, _ties = score(probs, rows, cols, target_cols[rng.permutation(len(rows))], ks)
        for k in ks:
            nulls[k].append(s[k])
    return {f"top{k}": {"observed": observed[k], "null_mean": float(np.mean(nulls[k])),
                        "null_max": float(np.max(nulls[k])),
                        "p": (1 + sum(v >= observed[k] - 1e-12 for v in nulls[k])) / (1 + n_perm)} for k in ks}


def full_set(probs, col, n_perm, rng, ks=KS):
    """Every sample against every candidate, with its permutation null."""
    rows = np.arange(len(col))
    obs, ties = score(probs, rows, None, col, ks)
    out = {"n_samples": int(len(rows)), "n_candidates": int(probs.shape[1]), "tied_samples": ties,
           **{f"top{k}": obs[k] for k in ks}, "chance_top1": 1 / probs.shape[1], "chance_top10": 10 / probs.shape[1]}
    out["null"] = permutation_null(probs, rows, None, col, obs, n_perm, rng, ks)
    return out


def size_sweep(probs, col, sizes, draws, rng, ks=KS):
    """One entry per candidate-set size N (see the module docstring); a size above the full set is reported as
    skipped."""
    V = probs.shape[1]
    allrows = np.arange(len(col))
    out = []
    for n in sizes:
        if n > V:
            out.append({"N": int(n), "skipped": f"more than the {V} candidates of the test set"})
            continue
        d = 1 if n == V else draws
        obs = {k: [] for k in ks}
        nul = {k: [] for k in ks}
        ties = 0
        for _ in range(d):
            shuffled = col[rng.permutation(len(col))]
            if n == V:
                s, t = score(probs, allrows, None, col, ks)
                p, _t = score(probs, allrows, None, shuffled, ks)
            else:
                pi = rng.permutation(V)
                first, rest = np.sort(pi[:n]), np.sort(pi[:n - 1])
                s, t = score_sets(probs, col, first, rest, ks)
                p, _t = score_sets(probs, shuffled, first, rest, ks)
            for k in ks:
                obs[k].append(s[k])
                nul[k].append(p[k])
            ties += t
        e = {"N": int(n), "draws": d, "n_samples": int(len(col)), "tied_samples": ties}
        for k in ks:
            o, q = np.array(obs[k]), np.array(nul[k])
            e[f"top{k}_mean"] = float(o.mean())
            e[f"top{k}_sd"] = float(o.std(ddof=1)) if d > 1 else None
            e[f"chance_top{k}"] = min(1.0, k / n)
            e[f"null_top{k}_mean"] = float(q.mean())
            e[f"p_top{k}_paired"] = float((1 + (q >= o - 1e-12).sum()) / (1 + d))   # a tie counts
        out.append(e)
    return out


def by_group(probs, col, groups, n_perm, rng, ks=KS):
    """{group: full-set scores of its samples, with n_perm permutations inside the group}; `groups` holds one label
    per sample."""
    out = {}
    for g in sorted(set(groups.tolist())):
        rows = np.flatnonzero(groups == g)
        obs, ties = score(probs, rows, None, col[rows], ks)
        out[str(g)] = {"n_samples": int(len(rows)), "tied_samples": ties, **{f"top{k}": obs[k] for k in ks},
                       "null": permutation_null(probs, rows, None, col[rows], obs, n_perm, rng, ks)}
    return out


def target_columns(vocab, targets):
    """The column of each sample's true segment: vocab holds the candidates' segment hashes (columns), targets each
    sample's. Refuses a target that is not a candidate, or repeated candidates."""
    vocab, targets = np.asarray(vocab), np.asarray(targets)
    order = np.argsort(vocab, kind="stable")
    sv = vocab[order]
    if len(sv) > 1 and (sv[1:] == sv[:-1]).any():
        raise ValueError("the candidate segments repeat")
    pos = np.searchsorted(sv, targets)
    pos[pos == len(sv)] = 0
    if not (sv[pos] == targets).all():
        raise ValueError("some true segments are not among the candidates")
    return order[pos]


def evaluate(probs, vocab, targets, sizes, draws, n_perm, seed, groups=None, ks=KS):
    """Everything E4.5 takes from one model's saved probabilities: the full set with its null, the size sweep and,
    when `groups` is given (one label per sample), the per-group scores. One RandomState(seed) draws, in this order,
    the full-set permutations, the sweep's subsets and permutations, and the groups' permutations."""
    probs = np.asarray(probs)
    col = target_columns(vocab, targets)
    rng = np.random.RandomState(seed)
    out = {"seed": seed, "n_perm": n_perm, "draws": draws, "full": full_set(probs, col, n_perm, rng, ks),
           "sizes": size_sweep(probs, col, sizes, draws, rng, ks)}
    if groups is not None:
        out["groups"] = by_group(probs, col, np.asarray(groups), n_perm, rng, ks)
    return out
