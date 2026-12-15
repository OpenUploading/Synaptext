"""Known-answer tests for the patched Tang et al. 2023 evaluation metrics (decoding/utils_eval.py).

Runs the metric classes exactly as evaluate_predictions.py builds them -- WER(use_score=True),
BLEU(n=1), METEOR(), BERTSCORE(rescale=False, score="recall") -- on toy windows whose scores
can be worked out by hand. Each window is a list of words, as segment_data() produces.

Note: the repo's WER returns 1 - WER (a similarity, and it can go negative); Tang et al. Table 1
prints the error rate. Convert before comparing.

Run in a workspace that has the tang2023 env, NLTK data and roberta-large in the HF cache):
    SEMDEC_WORK=$SYNAPTEXT_ROOT/work/semantic-decoding CUDA_VISIBLE_DEVICES="" \
        $SYNAPTEXT_ROOT/envs/tang2023/bin/python -m pytest -q families/semantic_fmri/test_metrics.py
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("SEMDEC_WORK", os.path.expandvars("$SYNAPTEXT_ROOT/work/semantic-decoding")))
sys.path.insert(0, str(WORK / "decoding"))

w = str.split  # "a b c" -> ["a", "b", "c"]


@pytest.fixture(scope="module")
def ue():
    if not (WORK / "decoding" / "utils_eval.py").exists():
        pytest.skip(f"working copy not found at {WORK}")
    import utils_eval
    return utils_eval


# --- environment and upstream changes -------------------------------------------------------------------

def test_load_metric_available():
    """Spec section 2 item 1: load_metric exists only in datasets < 3; the env pins 2.7.0."""
    import datasets
    assert datasets.__version__ == "2.7.0"
    assert hasattr(datasets, "load_metric")


def test_patches_applied(tmp_path):
    """The work clone is the locked upstream commit plus the whole edit series (edits/series, as setup.sh applies it),
    file for file: the series is applied to a fresh checkout and every file it changes or adds is compared. Whether
    the edits give the same files as the patches they stand for is tests/test_span_edits.py's check."""
    series = [l.split()[0] for l in (HERE / "edits" / "series").read_text().splitlines()
              if l.strip() and not l.startswith("#")]
    assert len(series) == 6   # 0001-0005 evaluation fixes, 0006 GPU ridge
    bench = next((str(c) for c in (os.environ.get("SYNAPTEXT_BIN"),
                                   Path(os.path.expandvars("$SYNAPTEXT_ROOT/bin/synaptext")), shutil.which("synaptext"))
                  if c and Path(c).is_file() and os.access(c, os.X_OK)), None)
    assert bench, "no synaptext CLI to apply the edit files: set SYNAPTEXT_BIN or build it"
    sha = [l for l in (HERE / "upstream.lock").read_text().splitlines() if l.strip() and not l.startswith("#")][0].split("@")[1]
    ref = tmp_path / "ref"
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True)
    assert git("clone", "-q", "--no-checkout", str(WORK), str(ref)).returncode == 0
    assert git("-C", str(ref), "-c", "advice.detachedHead=false", "checkout", "-q", sha).returncode == 0
    r = subprocess.run([bench, "--json", "_span_edits", "apply", "--to", str(ref), str(HERE / "edits" / "series")],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"the edit series does not apply to {sha}: {r.stdout[-2000:]}{r.stderr[-2000:]}"
    touched = json.loads(r.stdout)["sha256"]
    assert "decoding/utils_ridge/ridge_torch.py" in touched and len(touched) >= 7
    for f in sorted(touched):
        assert (WORK / f).read_bytes() == (ref / f).read_bytes(), f"{f} in {WORK} is not upstream + edits/series"
    # The GPU ridge is our own file, which the last edit file adds.
    rt = WORK / "decoding" / "utils_ridge" / "ridge_torch.py"
    assert rt.read_bytes() == (HERE / "ridge_torch.py").read_bytes(), f"{rt} is not families/semantic_fmri/ridge_torch.py"


def test_null_flag_required():
    """Spec section 2 item 5: evaluate_predictions.py must refuse to run without an explicit --null."""
    r = subprocess.run([sys.executable, str(WORK / "decoding" / "evaluate_predictions.py"),
                        "--subject", "S1", "--experiment", "perceived_speech", "--task", "x"],
                       capture_output=True, text=True, cwd=str(WORK))
    assert r.returncode == 2 and "--null" in r.stderr


# --- WER (repo convention: 1 - WER) --------------------------------------------------------------

def test_wer_known_answers(ue):
    m = ue.WER(use_score=True)
    ref = [w("the cat sat on a mat"), w("a b c d"), w("a b c d"), w("a b c"), w("a b"), w("a b c d"), []]
    pred = [w("the cat sat on a mat"),  # identical -> 1 - 0
            w("a b x d"),               # 1 substitution / 4 -> 1 - 0.25
            w("a b c d e"),             # 1 insertion / 4 -> 1 - 0.25
            w("b c"),                   # 1 deletion / 3 (unequal lengths: raised before patch 0002)
            w("c d e f"),               # 2 subs + 2 ins / 2 -> 1 - 2 = -1 (unbounded below)
            [],                         # empty prediction: 4 deletions / 4 -> 0
            w("anything")]              # empty reference: upstream rule, error = 1 -> 0
    np.testing.assert_allclose(m.score(ref, pred), [1.0, 0.75, 0.75, 1 - 1 / 3, -1.0, 0.0, 0.0], atol=1e-12)


def test_wer_error_mode(ue):
    """use_score=False returns the error rate (raised NameError before patch 0002)."""
    np.testing.assert_allclose(ue.WER(use_score=False).score([w("a b c d")], [w("a b x d")]), [0.25])


# --- BLEU-1 (HF datasets "bleu" = tensorflow/nmt compute_bleu, max_order=1) ----------------------

def test_bleu1_known_answers(ue):
    m = ue.BLEU(n=1)
    ref = [w("the cat sat on a mat"), w("a b c d"), w("a b c d"), w("the cat"), w("a b")]
    pred = [w("the cat sat on a mat"),  # 1.0
            w("a b x y"),               # unigram precision 2/4, same length -> 0.5
            w("a b"),                   # precision 1, brevity penalty exp(1 - 4/2) = e^-1
            w("the the the"),           # clipped counts: 1/3, longer than ref -> no penalty
            w("a b c d")]               # precision 2/4, longer -> 0.5
    np.testing.assert_allclose(m.score(ref, pred), [1.0, 0.5, math.exp(-1), 1 / 3, 0.5], atol=1e-12)


def test_bleu1_empty_prediction_raises(ue):
    """Known upstream limitation, left unpatched: a window with no predicted word divides by zero in
    compute_bleu (length ratio 0). Decoded and null sequences share the predicted word times, so this only
    happens if the word-rate model predicts no word for a whole 20 s window; the run then stops loudly."""
    with pytest.raises(ZeroDivisionError):
        ue.BLEU(n=1).score([w("a b")], [[]])


def test_bleu1_windows_independent(ue):
    """add_batch/compute per window: a window's score must not depend on the windows before it."""
    m = ue.BLEU(n=1)
    alone = m.score([w("a b c d")], [w("a b x y")])
    after = m.score([w("the cat sat"), w("a b c d")], [w("dogs bark loudly"), w("a b x y")])
    np.testing.assert_allclose(after, [0.0, alone[0]], atol=1e-12)


# --- METEOR (HF datasets "meteor" = nltk 3.8.1 single_meteor_score, alpha 0.9, beta 3, gamma 0.5) -
# score = Fmean * (1 - 0.5 * (chunks / matches) ** 3), Fmean = P R / (0.9 P + 0.1 R)

def test_meteor_known_answers(ue):
    m = ue.METEOR()
    fmean = lambda p, r: p * r / (0.9 * p + 0.1 * r)
    ref = [w("the cat sat on a mat"), w("piano music tonight"), w("the cat sat on a mat"),
           w("dogs run"), w("a red auto"), w("a large house")]
    pred = [w("the cat sat on a mat"),  # 6 exact matches, 1 chunk
            w("green apple tree"),      # no match -> 0
            w("the cat"),               # P = 1, R = 2/6, 1 chunk of 2
            w("dog runs"),              # 2 Porter-stem matches, 1 chunk
            w("a red car"),             # 2 exact + 1 WordNet synonym (car ~ auto), 1 chunk
            w("a big house")]           # big ~ large is NOT matched: nltk 3.8.1 runs the synonym stage on
                                        # Porter stems ("larg"), so 2 matches in 2 chunks
    expected = [1 - 0.5 * (1 / 6) ** 3,
                0.0,
                fmean(1.0, 2 / 6) * (1 - 0.5 * (1 / 2) ** 3),
                1 - 0.5 * (1 / 2) ** 3,
                1 - 0.5 * (1 / 3) ** 3,
                fmean(2 / 3, 2 / 3) * (1 - 0.5 * (2 / 2) ** 3)]
    np.testing.assert_allclose(m.score(ref, pred), expected, atol=1e-9)


# --- BERTScore (roberta-large layer 17, recall, no baseline rescaling, IDF weights) ---------------

@pytest.fixture(scope="module")
def bert(ue):
    import bert_score
    init = bert_score.BERTScorer.__init__
    # bert_score builds the IDF table with a 4-process Pool by default; keep it to 2 cores
    bert_score.BERTScorer.__init__ = lambda self, *a, **kw: init(self, *a, **{**kw, "nthreads": 2})
    idf_sents = np.array(["the man walked his dog in the park", "stock prices fell sharply on monday",
                          "she opened the window and looked outside", "we drove to the coast for the weekend"])
    try:
        return ue.BERTSCORE(idf_sents=idf_sents, rescale=False, score="recall")
    finally:
        bert_score.BERTScorer.__init__ = init


def test_bertscore_identical_and_empty(bert):
    ref = [w("the man walked his dog in the park"), w("she opened the window")]
    pred = [w("the man walked his dog in the park"), []]
    np.testing.assert_allclose(bert.score(ref, pred), [1.0, 0.0], atol=1e-4)


def test_bertscore_ordering(bert):
    ref = [w("the man walked his dog in the park")] * 2
    pred = [w("a man was walking a dog through the park"), w("stock prices fell sharply on monday")]
    para, unrelated = bert.score(ref, pred)
    assert 0 < unrelated < para < 1
    # un-rescaled roberta-large recall sits high even for unrelated text (Table 1 null ~ 0.79)
    assert unrelated > 0.7
