"""Score GLIM test outputs (glim_shim.py) the ways the E2.1 / E2.6 targets were scored, plus the bench's controls.

Inputs: <run>/test_<variant>/{metrics.json, samples.json} for variant in eeg, noise, zero, shuffled, and the split
table glim_prep.sh writes (one row per EEG-text pair: dataset, task, subject, text uid, input text, phase).

What is computed, per variant:
  glim        GLIM's own logged test metrics, as its paper's Table 1 reads them (arXiv 2505.17099 v1): mean BLEU1@MTV,
              BLEU2@MTV (torchmetrics BLEU of the generated text against the 8 text variants, per sample, averaged),
              ROUGE1@RAW (ROUGE-1 recall against the raw sentence), the EEG-text retrieval accuracy top-1 / top-5
              among 24 candidates, and the sentiment, relation and corpus classification accuracies. Table 1's
              retrieval is read as test_step's per-batch value (retrieval_acc1_batch, retrieval_acc5_batch): the mean
              over 92 batches of 24 distinct sentences, 2208 pairs. The paper averages over "subgroups of 24
              sentences" and does not name the logged metric; the reading rests on the numbers: all 16 ACC-1 and
              ACC-5 values of Table 1 are k/2208 to 4 decimals (SPEC.md §2.3, note of 2026-12-28). cal_and_log's
              strict group metric (retrieval_acc1, retrieval_acc5: the first 24 samples of each (task, dataset,
              subject, raw task) group with at least 24, 59 groups) is reported beside it.
  orig_ref    SemKey v3 Table 2 "Standard (w/o MTV)": BLEU against the original sentence only. GLIM computes this per
              sample as BLEU1@RAW / BLEU2@RAW (torchmetrics bleu_score, whitespace tokens, no smoothing, the
              T5-decoded raw sentence as the one reference); the mean over samples is the measured value. The
              corpus-level BLEU-1 over the same pairs is reported beside it. SemKey does not name its BLEU code;
              this choice is the bench's (SPEC.md §2.3), fixed before any number was seen.
  nway        SemKey v3 §3.3, Eq. 3: generated-text identification. Generated text and reference sentences are
              embedded with a Sentence Transformer (SemKey names none; the bench pins
              sentence-transformers/all-MiniLM-L6-v2 @ 1110a24: mean pooling over tokens, L2 normalised, 256
              tokens, the model's own sentence-transformers pipeline) and compared by cosine similarity. A trial
              wins when the generated text is closer to its own sentence than to each of N-1 distractors. SemKey
              samples distractors at random in M = 1000 trials and does not say from what pool; the bench draws
              them without replacement from the other unique sentences of the test set (a sentence never competes
              with itself). Measured value: the exact expectation of that Monte-Carlo estimate (mean over samples
              of C(K - r, N - 1) / C(K, N - 1), K = unique sentences - 1, r = distractors scoring >= the own
              sentence); the literal estimate (M = 1000, seeds 0-6, mean and SD) and a pair-weighted pool (every
              other test pair of a different sentence, M = 20000) are reported beside it. N in 2, 4, 10, 24.
  null        Permutation null of the output-reference pairing (evaluation rule 2): the sentences of a dataset, the
              ones its participants read, are exchanged, none kept (sentence_exchange, seeds 1..P), and every output is
              scored against the sentence its own was exchanged for, for BLEU1@RAW and 24-way identification;
              p = (1 + #null >= obs) / (1 + P), over all samples and per participant. The exchange is the same for
              everyone who read a sentence: their outputs are not independent.
  null_within_task  The same with the sentences exchanged within a (dataset, raw task) group only. The tasks have their
              own texts (film reviews in SR, biographies in NR and TSR), so an output that tells the task but not the
              sentence beats the first null and not this one.
  leak        Test sentences that also occur in a training split of another (dataset, task) group (GLIM's split is
              text-disjoint only within a group; the NR/TSR duplicates cross groups): counts, and the metrics on
              the leak-free subset.
  paired      EEG against each control on the same samples: mean per-sample difference of BLEU1@RAW, BLEU1@MTV and
              24-way win probability, with a one-sided sign-flip permutation p (EEG > control, 10000 draws). The
              differences of one sentence, over its readers, flip together.

Pure functions (bleu1, nway_exact, nway_mc, ...) use numpy only, so the core env's tests can import this file; torch,
transformers and torchmetrics are imported where the CLI needs them.

Usage (glim env): python families/reading_eeg/glim_scores.py --run <raw dir> --split <split_rows.json> \
                      --st-model sentence-transformers/all-MiniLM-L6-v2 --st-revision <sha> --out <scores.json>
"""
import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import upstream_shim as U  # noqa: E402  (norm: stdlib only)

VARIANTS = ("eeg", "noise", "zero", "shuffled")
CONTROLS = ("noise", "zero", "shuffled")
NWAY = (2, 4, 10, 24)
MC_TRIALS, MC_SEEDS = 1000, tuple(range(7))     # SemKey: M = 1000 trials; Appendix A: 7 seeds
PAIR_TRIALS = 20000
N_PERM = 1000
N_SIGNFLIP = 10000
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ST_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ST_MAX_TOKENS = 256
RETRIEVAL_N = 24


# ----------------------------------------------------------------------------------------------- pure helpers ---
def norm(s: str) -> str:
    """Sentence key: NFKC, collapsed whitespace, casefolded (upstream_shim.norm)."""
    return U.norm(s)


def loose(s: str) -> str:
    """Looser key: letters and digits only, after NFKD with accents dropped (spelling variants such as Marić / Maria
    still differ; make_disjoint_split.py handles those with a fuzzy match for E2.5)."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^0-9a-z]+", "", s.casefold())


def bleu1(pred: str, ref: str) -> float:
    """torchmetrics.functional.text.bleu_score([pred], [ref], n_gram=1) for one pair, without torch: whitespace
    tokens, clipped unigram precision times the brevity penalty exp(1 - r / c) when c <= r; 0 if nothing matches."""
    p, r = pred.split(), ref.split()
    if not p:
        return 0.0
    rc = Counter(r)
    match = sum(min(n, rc[w]) for w, n in Counter(p).items())
    if match == 0:
        return 0.0
    c, rl = len(p), len(r)
    bp = 1.0 if c > rl else math.exp(1 - rl / c)
    return bp * match / c


def nway_exact(sim: np.ndarray, pos: np.ndarray, n: int) -> np.ndarray:
    """Per row i, the probability that sim[i, pos[i]] beats n - 1 distractors drawn without replacement from the
    other columns: C(K - r, n - 1) / C(K, n - 1), K = columns - 1, r = other columns scoring >= the positive."""
    rows = np.arange(sim.shape[0])
    s = sim[rows, pos][:, None]
    r = (sim >= s).sum(1) - 1                     # the positive column itself is counted once by >=
    k = sim.shape[1] - 1
    if n - 1 > k:
        raise ValueError(f"{n}-way needs {n - 1} distractors, the pool has {k}")
    p = np.ones(sim.shape[0])
    for j in range(n - 1):
        p *= np.clip(k - r - j, 0, None) / (k - j)
    return p


def nway_mc(sim: np.ndarray, pos: np.ndarray, n: int, trials: int, seed: int) -> float:
    """SemKey's estimate: `trials` draws of (sample, n - 1 distractor columns), the fraction the positive wins
    strictly."""
    rng = np.random.default_rng(seed)
    k = sim.shape[1]
    wins = 0
    for _ in range(trials):
        i = rng.integers(sim.shape[0])
        others = np.delete(np.arange(k), pos[i])
        neg = rng.choice(others, size=n - 1, replace=False)
        wins += sim[i, pos[i]] > sim[i, neg].max()
    return wins / trials


def nway_mc_pairs(gen: np.ndarray, ref: np.ndarray, keys: list, n: int, trials: int, seed: int) -> float:
    """The pair-weighted variant: distractors are the reference embeddings of other test pairs with a different
    sentence (a sentence read by many participants is drawn more often). gen, ref: unit-norm rows per sample."""
    rng = np.random.default_rng(seed)
    keys = np.asarray(keys)
    wins = 0
    for _ in range(trials):
        i = rng.integers(len(keys))
        pool = np.flatnonzero(keys != keys[i])
        neg = rng.choice(pool, size=n - 1, replace=False)
        wins += gen[i] @ ref[i] > (ref[neg] @ gen[i]).max()
    return wins / trials


def perm_p(obs: float, null: np.ndarray) -> float:
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def signflip_p(d: np.ndarray, draws: int, seed: int = 0, unit=None) -> float:
    """One-sided p of mean(d) > 0 under random sign flips of the paired differences. unit: a label per difference;
    the differences of one unit are not independent (one sentence, many readers) and flip together."""
    rng = np.random.default_rng(seed)
    if unit is not None:
        d = np.bincount(np.unique(unit, return_inverse=True)[1], weights=d)
    obs = d.mean()
    null = (rng.choice([-1.0, 1.0], size=(draws, len(d))) * d).mean(1)
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + draws))


def sentence_exchange(group: list, seed: int) -> np.ndarray:
    """new[j]: the sentence that takes the place of sentence j, another one of the same group, each used once. A group
    of one sentence has no other: such sentences join the largest group."""
    rng = np.random.default_rng(seed)
    size = Counter(group)
    big = max(sorted(size), key=lambda g: size[g])
    label = np.array([g if size[g] > 1 else big for g in group], dtype=object)
    new = np.empty(len(group), dtype=int)
    for g in sorted(set(label)):
        idx = np.flatnonzero(label == g)
        if len(idx) < 2:
            raise ValueError("fewer than two sentences: nothing to exchange")
        p = rng.permutation(len(idx))
        while (p == np.arange(len(idx))).any():
            p = rng.permutation(len(idx))
        new[idx] = idx[p]
    return new


def mean_sd(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else None


def glim_logged(metrics: dict) -> dict:
    """GLIM's test metrics from metrics.json: means, group-level retrieval (groups with >= 24 samples), batch-level
    retrieval."""
    out = {}
    for k_out, k_in in (("bleu1_mtv", "test/mean_BLEU1@MTV"), ("bleu2_mtv", "test/mean_BLEU2@MTV"),
                        ("rouge1_mtv", "test/mean_ROUGE1@MTV"), ("rouge1_raw", "test/mean_ROUGE1@RAW"),
                        ("sentiment_acc1", "test/mean_sentiment_cls_acc_top01"),
                        ("relation_acc1", "test/mean_relation_cls_acc_top01"),
                        ("relation_acc3", "test/mean_relation_cls_acc_top03"),
                        ("corpus_acc", "test/mean_corpus_cls_acc")):
        if k_in in metrics:
            out[k_out] = metrics[k_in]
    for top in ("01", "05", "10"):
        g = [v for k, v in metrics.items() if k.startswith(f"test/retrieval_acc_top{top}-") and "-batch" not in k]
        b = [v for k, v in metrics.items() if k.startswith(f"test/retrieval_acc_top{top}-batch")]
        if g:
            out[f"retrieval_acc{int(top)}"] = float(np.mean(g))
            out[f"retrieval_acc{int(top)}_n_groups"] = len(g)
        if b:
            out[f"retrieval_acc{int(top)}_batch"] = float(np.mean(b))
            out[f"retrieval_acc{int(top)}_n_batches"] = len(b)
    return out


def leak_table(split_rows: list) -> dict:
    """For each test sentence (norm key): whether it is in a training (or validation) split of another group."""
    train_n, train_l, val_n = set(), set(), set()
    for r in split_rows:
        if r["phase"] == "train":
            train_n.add(norm(r["input_text"]))
            train_l.add(loose(r["input_text"]))
        elif r["phase"] == "val":
            val_n.add(norm(r["input_text"]))
    out = {}
    for r in split_rows:
        if r["phase"] == "test":
            out[r["text_uid"]] = {"in_train": norm(r["input_text"]) in train_n,
                                  "in_train_loose": loose(r["input_text"]) in train_l,
                                  "in_val": norm(r["input_text"]) in val_n}
    return out


# ------------------------------------------------------------------------------------------------ embeddings ----
def embed(texts: list, model: str, revision: str, device: str) -> np.ndarray:
    """Sentence-transformers all-MiniLM-L6-v2 pipeline (Transformer, mean Pooling, Normalize) with plain
    transformers: token embeddings averaged under the attention mask, then L2-normalised. Unit-norm rows."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    net = AutoModel.from_pretrained(model, revision=revision).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            b = tok(texts[i:i + 256], padding=True, truncation=True, max_length=ST_MAX_TOKENS, return_tensors="pt")
            b = {k: v.to(device) for k, v in b.items()}
            h = net(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, p=2, dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# ------------------------------------------------------------------------------------------------- per variant --
def score_variant(rows: list, metrics: dict, leak: dict, st, device: str) -> dict:
    """All scores of one variant. rows: samples.json (with text_uid, raw_input_text, Subject, ...)."""
    gen = [r["Generated Text"] for r in rows]
    ref = [r["Input Text"] for r in rows]               # the T5-decoded raw sentence: GLIM's BLEU1@RAW reference
    uids = [int(r["text_uid"]) for r in rows]
    subj = [r["Subject"] for r in rows]
    n = len(rows)
    res = {"n_samples": n, "n_unique_sentences": len(set(uids)), "n_participants": len(set(subj)),
           "n_distinct_outputs": len(set(gen)),
           "mean_output_words": float(np.mean([len(g.split()) for g in gen]))}
    res["glim"] = glim_logged(metrics)

    # --- original-reference BLEU (SemKey Table 2 "Standard") ---
    b1 = np.array([r["GM"]["BLEU1@RAW"] for r in rows], dtype=float)
    b2 = np.array([r["GM"]["BLEU2@RAW"] for r in rows], dtype=float)
    mine = np.array([bleu1(g, t) for g, t in zip(gen, ref)])
    res["orig_ref"] = {"bleu1": float(b1.mean()), "bleu2": float(b2.mean()),
                       "bleu1_recomputed_max_abs_diff": float(np.abs(mine - b1).max())}
    from torchmetrics.functional.text import bleu_score
    res["orig_ref"]["bleu1_corpus"] = float(bleu_score(gen, [[t] for t in ref], n_gram=1))
    res["orig_ref"]["bleu2_corpus"] = float(bleu_score(gen, [[t] for t in ref], n_gram=2))
    mtv = np.array([r["Bleu1"] for r in rows], dtype=float)
    res["bleu1_mtv_from_rows"] = float(mtv.mean())

    # --- unique sentences (by text uid) and embeddings ---
    sent_ids = sorted(set(uids))
    col = {u: j for j, u in enumerate(sent_ids)}
    sent_text = {}
    for u, t in zip(uids, ref):
        sent_text.setdefault(u, t)
    pos = np.array([col[u] for u in uids])
    g_emb = st(gen)
    s_emb = st([sent_text[u] for u in sent_ids])
    sim = g_emb @ s_emb.T                                    # cosine: unit-norm rows
    nw = {}
    for k in NWAY:
        if k - 1 > len(sent_ids) - 1:
            continue
        p = nway_exact(sim, pos, k)
        mc = [nway_mc(sim, pos, k, MC_TRIALS, s) for s in MC_SEEDS]
        m, sd = mean_sd(mc)
        pw = nway_mc_pairs(g_emb, s_emb[pos], uids, k, PAIR_TRIALS, 0)
        nw[f"{k}way"] = {"exact": float(p.mean()), "mc_mean": m, "mc_sd": sd, "pairs_mc": pw, "chance": 1 / k}
    res["nway"] = nw
    k24 = min(RETRIEVAL_N, len(sent_ids))               # 24 on real data; tiny test sets use what they have
    p24 = nway_exact(sim, pos, k24)
    res["nway_setup"] = {"model": ST_MODEL, "revision": ST_REVISION, "pool": "unique test sentences",
                         "pool_size": len(sent_ids), "mc_trials": MC_TRIALS, "mc_seeds": list(MC_SEEDS),
                         "pairs_mc_trials": PAIR_TRIALS}

    # --- permutation null of the pairing (BLEU1@RAW, 24-way exact), overall and per participant ---
    bm = np.array([[bleu1(g, sent_text[u]) for u in sent_ids] for g in gen])   # BLEU1 of every output vs every sentence
    obs_b, obs_w = bm[np.arange(n), pos], p24
    subj_idx = {}
    for i, s in enumerate(subj):
        subj_idx.setdefault(s, []).append(i)
    read_in = {}                                            # where a sentence was read: (dataset, raw task)
    for r, u in zip(rows, uids):
        read_in.setdefault(u, (r["Dataset"], r["Raw Task Key"]))

    def pairing_null(group: list, unit: str) -> tuple:
        """The null of one exchange of the sentences, and each participant's p-values against it."""
        null_b, null_w, per = np.empty(N_PERM), np.empty(N_PERM), {s: ([], []) for s in subj_idx}
        for t in range(N_PERM):
            new = sentence_exchange(group, seed=t + 1)[pos]
            pb = bm[np.arange(n), new]
            pw = nway_exact(sim, new, k24)
            null_b[t], null_w[t] = pb.mean(), pw.mean()
            for s, idx in subj_idx.items():
                per[s][0].append(pb[idx].mean())
                per[s][1].append(pw[idx].mean())
        ps = {s: (perm_p(obs_b[idx].mean(), np.array(per[s][0])), perm_p(obs_w[idx].mean(), np.array(per[s][1])))
              for s, idx in sorted(subj_idx.items())}
        return {
            "n_permutations": N_PERM, "unit": unit,
            "bleu1_orig": {"observed": float(obs_b.mean()), "null_mean": float(null_b.mean()),
                           "null_sd": float(null_b.std(ddof=1)), "p": perm_p(obs_b.mean(), null_b)},
            "nway24_exact": {"observed": float(obs_w.mean()), "null_mean": float(null_w.mean()),
                             "null_sd": float(null_w.std(ddof=1)), "p": perm_p(obs_w.mean(), null_w)},
            "n_participants_p05_bleu1_orig": sum(b < 0.05 for b, _ in ps.values()),
            "n_participants_p05_nway24": sum(w < 0.05 for _, w in ps.values()),
        }, ps
    text = "output-reference pairing: the sentences of a {} exchanged, none kept, the same for every reader"
    res["null"], ps = pairing_null([read_in[u][0] for u in sent_ids], text.format("dataset"))
    res["null_within_task"], ps_task = pairing_null(["|".join(read_in[u]) for u in sent_ids],
                                                    text.format("(dataset, raw task) group"))
    res["per_participant"] = {
        s: {"n": len(idx), "bleu1_orig": float(obs_b[idx].mean()), "bleu1_orig_p": ps[s][0],
            "bleu1_orig_within_task_p": ps_task[s][0], "nway24_exact": float(obs_w[idx].mean()), "nway24_p": ps[s][1],
            "nway24_within_task_p": ps_task[s][1]} for s, idx in sorted(subj_idx.items())}

    # --- leak-free subset ---
    if leak:
        lk = np.array([leak[u]["in_train"] for u in uids])
        ll = np.array([leak[u]["in_train_loose"] for u in uids])
        free = ~(lk | ll)
        res["leak"] = {"test_sentences": len(sent_ids),
                       "sentences_in_other_group_train": sum(leak[u]["in_train"] for u in sent_ids),
                       "sentences_in_other_group_train_loose": sum(leak[u]["in_train_loose"] for u in sent_ids),
                       "samples_leaky": int((~free).sum()), "samples_leak_free": int(free.sum())}
        if free.any():
            res["leak"]["leak_free"] = {"bleu1_mtv": float(mtv[free].mean()), "bleu1_orig": float(b1[free].mean()),
                                        "nway24_exact": float(obs_w[free].mean())}
        if (~free).any():
            res["leak"]["leaky"] = {"bleu1_mtv": float(mtv[~free].mean()), "bleu1_orig": float(b1[~free].mean()),
                                    "nway24_exact": float(obs_w[~free].mean())}
    res["_per_sample"] = {"keys": [f"{r['Dataset']}|{r['Raw Task Key']}|{r['Subject']}|{r['text_uid']}" for r in rows],
                          "bleu1_orig": b1.tolist(), "bleu1_mtv": mtv.tolist(), "nway24": obs_w.tolist()}
    return res


def paired(eeg: dict, ctl: dict) -> dict:
    """EEG minus control on the same samples (matched by dataset, task, subject, text uid; repeats by occurrence)."""
    def index(ps):
        seen, out = Counter(), {}
        for j, k in enumerate(ps["keys"]):
            out[(k, seen[k])] = j
            seen[k] += 1
        return out
    a, b = index(eeg["_per_sample"]), index(ctl["_per_sample"])
    common = sorted(set(a) & set(b))
    sentence = [k.rsplit("|", 1)[1] for k, _ in common]
    out = {"n_matched": len(common), "n_sentences": len(set(sentence)), "p_unit": "sentence: its readers flip together"}
    for m in ("bleu1_orig", "bleu1_mtv", "nway24"):
        d = np.array([eeg["_per_sample"][m][a[c]] - ctl["_per_sample"][m][b[c]] for c in common])
        out[m] = {"mean_diff": float(d.mean()), "p_eeg_greater": signflip_p(d, N_SIGNFLIP, unit=sentence)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="raw run dir with test_<variant>/ subdirs")
    ap.add_argument("--split", required=True, help="split_rows.json from glim_prep.sh")
    ap.add_argument("--st-model", default=ST_MODEL)
    ap.add_argument("--st-revision", default=ST_REVISION)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(a.run)
    leak = leak_table(json.loads(Path(a.split).read_text()))
    cache = {}

    def st(texts):
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            for t, e in zip(missing, embed(missing, a.st_model, a.st_revision, device)):
                cache[t] = e
        return np.stack([cache[t] for t in texts])

    scores = {}
    for v in VARIANTS:
        d = run / f"test_{v}"
        if not (d / "done").exists():
            continue
        rows = json.loads((d / "samples.json").read_text())
        metrics = json.loads((d / "metrics.json").read_text())
        scores[v] = score_variant(rows, metrics, leak, st, device)
        print(f"[glim_scores] {v}: n={scores[v]['n_samples']} BLEU1@MTV {scores[v]['glim'].get('bleu1_mtv')} "
              f"BLEU1 orig {scores[v]['orig_ref']['bleu1']:.4f} 24-way {scores[v]['nway'].get('24way', {}).get('exact')}",
              flush=True)
    if "eeg" in scores:
        for c in CONTROLS:
            if c in scores:
                scores[f"eeg_minus_{c}"] = paired(scores["eeg"], scores[c])
    for v in VARIANTS:
        if v in scores:
            (run / f"test_{v}" / "per_sample_scores.json").write_text(json.dumps(scores[v].pop("_per_sample")))
    scores["embedding_device"] = device
    Path(a.out).write_text(json.dumps(scores, indent=1))
    print(f"[glim_scores] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
