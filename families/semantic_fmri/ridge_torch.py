"""GPU (torch) versions of ridge(), ridge_corr() and bootstrap_ridge() of ridge.py, and train_EM's noise-model
residual covariance. The bench's own file, not part of upstream: the last edit file of edits/series adds it to
decoding/utils_ridge/ridge_torch.py of the working copy, and the ridge.py that edit 0006 changes imports it from there
(tests/test_semantic_fmri_ridge_gpu.py builds its tree the same way).

ridge.py calls these when SEMDEC_DEVICE is a CUDA device (the bench fits no model on CPU). The
algorithm is upstream's, written here in its own structure: one Python `random.shuffle` per bootstrap picks the
held-out blocks of rows (so the random state advances as upstream's does); the same SVD; singcutoff truncation where
upstream truncates (ridge_corr, i.e. every bootstrap sample) and not where it does not (ridge, the final weights);
normalpha; the correlation or R^2 (use_corr=False) fit metric with NaN -> 0; per response the alpha with the highest
fit metric averaged over the bootstraps; the final weights from the SVD of the full training set. Everything runs in
float64, as upstream's numpy did (the hf5 responses are float64 and make_delayed/get_stim build float64 arrays).
Results come back as numpy float64 arrays.

What differs is only where the work runs and how it is grouped: responses (voxels) are processed in column blocks,
which changes no number, since U^T R, the predictions, the fit metric and the weights are computed per column. The
block size keeps the blocks' working set within SEMDEC_RIDGE_MEM_MIB (default 6144 MiB), on top of the stimulus SVD
factors. SEMDEC_SVD_DRIVER picks the cuSOLVER SVD driver (default gesvd); CPU tensors use LAPACK gesdd, as numpy does.
"""
import logging
import os
import random
import time

import numpy as np
import torch

from utils_ridge.utils import counter

F64 = torch.float64
_inner_logger = logging.getLogger("ridge_corr")  # the logger upstream's bootstrap_ridge leaves ridge_corr with


def _device(device=None):
    return torch.device(device or os.environ.get("SEMDEC_DEVICE", "cpu"))


def _budget():
    return int(float(os.environ.get("SEMDEC_RIDGE_MEM_MIB", "6144")) * 2**20)


def _blocks(ncols, per_col_bytes):
    """Column slices whose working set stays within the budget (at least one column per block)."""
    n = int(max(1, min(ncols, _budget() // max(1, per_col_bytes))))
    return [slice(b, min(b + n, ncols)) for b in range(0, ncols, n)]


def _t(a, device):
    """numpy array -> float64 tensor on device (F-ordered column blocks transfer without a host copy)."""
    return torch.as_tensor(np.asarray(a), dtype=F64).to(device)


def _zs(v):
    return (v - v.mean(0)) / v.std(0, unbiased=False)  # upstream zs: numpy std, ddof 0


def _svd(x):
    if x.device.type == "cuda":
        return torch.linalg.svd(x, full_matrices=False, driver=os.environ.get("SEMDEC_SVD_DRIVER", "gesvd"))
    return torch.linalg.svd(x, full_matrices=False)


def _peak_mib(dev):
    return torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else float("nan")


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _truncated_svd(Rstim_t, singcutoff, logger):
    """ridge_corr's SVD with the tiny singular values dropped."""
    U, S, Vh = _svd(Rstim_t)
    origsize = S.shape[0]
    ngoodS = int((S > singcutoff).sum())
    U, S, Vh = U[:, :ngoodS], S[:ngoodS], Vh[:ngoodS]
    logger.info("SVD: %d of %d singular values above %g kept, U %s" % (ngoodS, origsize, singcutoff, tuple(U.shape)))
    return U, S, Vh


def _fit_metric(U, S, PVh, nalphas, RR, PR, use_corr):
    """(A, b) fit metric of one block of b responses, per alpha, as ridge_corr computes it."""
    UR = U.T @ RR
    out = torch.empty((len(nalphas), RR.shape[1]), dtype=F64, device=RR.device)
    zP = _zs(PR) if use_corr else None
    Pvar = None if use_corr else PR.var(0, unbiased=False)
    for i, na in enumerate(nalphas):
        D = S / (S ** 2 + float(na) ** 2)
        pred = (D * PVh) @ UR  # = np.dot(mult_diag(D, PVh, left=False), UR)
        if use_corr:
            r = (zP * _zs(pred)).mean(0)
        else:
            r = torch.clamp(1 - (PR - pred).var(0, unbiased=False) / Pvar, 0, 1)
        r[torch.isnan(r)] = 0
        out[i] = r
    return out


def _log_alphas(Rcorrs, alphas, corrmin, logger):
    for a, Rcorr in zip(alphas, Rcorrs):
        msg = "alpha %0.3f: metric mean %0.5f, max %0.5f; responses above %0.2f minus those below its negative: %d" % (
            a, np.mean(Rcorr), np.max(Rcorr), corrmin, (Rcorr > corrmin).sum() - (-Rcorr > corrmin).sum())
        if logger is not None:
            logger.info(msg)
        else:
            print(msg)


def _weights(U, S, Vh, alpha_list, nalphas_of_resp, resp_block, ncols, dev):
    """wt (N, M): for each alpha in alpha_list (in order, as upstream loops), the responses whose alpha equals it get
    Vh.T diag(S/(S^2+a^2)) (U^T nan_to_num(R))[:, sel]."""
    k, N = Vh.shape
    T = U.shape[0]
    wt = np.zeros((N, ncols))
    for sl in _blocks(ncols, 8 * (2 * T + k + N)):
        UR = U.T @ torch.nan_to_num(resp_block(sl))
        av = nalphas_of_resp[sl]
        for ua in alpha_list:
            sel = np.nonzero(av == ua)[0]
            if len(sel) == 0:
                continue
            awt = (Vh.T * (S / (S ** 2 + float(ua) ** 2))) @ UR[:, torch.as_tensor(sel, device=dev)]
            wt[:, sl.start + sel] = awt.cpu().numpy()
        del UR
    return wt


def _split_rows(nrows, chunklen, nchunks):
    """One bootstrap's rows: (held-out, training) lists of row numbers.

    The rows are cut into consecutive blocks of chunklen; a trailing partial block is never held out. random.shuffle
    of the block numbers orders the blocks (one call; the permutation it makes depends only on the number of blocks
    and the state of Python's random), and the first nchunks of them are held out, block after block, each block's
    rows in increasing order. Training takes every other row, in increasing order.
    """
    blocks = list(range(nrows // chunklen))
    random.shuffle(blocks)
    held = [b * chunklen + r for b in blocks[:nchunks] for r in range(chunklen)]
    keep = np.ones(nrows, dtype=bool)
    keep[held] = False
    return held, np.flatnonzero(keep).tolist()


def _pick_alphas(scores, alphas, nalphas, joined, single_alpha, logger):
    """The penalty of each response from the bootstrap fit metrics `scores` (candidates x responses x bootstraps).

    A candidate's score for a response is its metric averaged over the bootstraps, and np.argmax picks the best
    (the first on a tie). Per response by default; with `joined` (lists of response numbers), per group, from the
    score averaged over the group's responses; with `single_alpha`, one candidate for every response, from the score
    averaged over all responses. The penalty is the candidate's value in nalphas (scaled by the largest singular value
    under normalpha), except for single_alpha, which keeps the unscaled value, as upstream does.
    """
    mean_over_boots = scores.mean(axis=2)
    nresp = scores.shape[1]
    if single_alpha:
        best = int(np.argmax(mean_over_boots.mean(axis=1)))
        logger.info("Alpha for every response: %0.3f (candidate %d)" % (alphas[best], best))
        return np.full(nresp, alphas[best])
    nalphas = np.asarray(nalphas)
    if joined is None:
        logger.info("Alpha per response: the best of %d candidates" % len(nalphas))
        return nalphas[np.argmax(mean_over_boots, axis=0)]
    logger.info("Alpha per group: %d groups" % len(joined))
    chosen = np.zeros(nresp)
    for group in joined:
        per_boot = scores[:, group, :].mean(axis=1)  # candidates x bootstraps: the group's mean metric
        chosen[group] = nalphas[int(np.argmax(per_boot.mean(axis=1)))]
    return chosen


def ridge(stim, resp, alpha, singcutoff=1e-10, normalpha=False, device=None):
    """ridge.ridge: weights (N, M) for one alpha or one alpha per response; no singcutoff truncation (as upstream)."""
    dev = _device(device)
    U, S, Vh = _svd(_t(stim, dev))
    if isinstance(alpha, (float, int)):
        alpha = np.ones(resp.shape[1]) * alpha
    nalphas = alpha * float(S[0]) if normalpha else alpha
    nalphas = np.asarray(nalphas)
    respF = np.asfortranarray(resp)
    return _weights(U, S, Vh, np.unique(nalphas), nalphas, lambda sl: _t(respF[:, sl], dev), resp.shape[1], dev)


def ridge_corr(Rstim, Pstim, Rresp, Presp, alphas, normalpha=False, dtype=np.single, corrmin=0.2,
               singcutoff=1e-10, use_corr=True, logger=logging.getLogger("ridge_corr"), device=None):
    """ridge.ridge_corr: list of A arrays (M,), the fit metric of each alpha on (Pstim, Presp)."""
    dev = _device(device)
    logger.info("SVD of the training stimulus")
    U, S, Vh = _truncated_svd(_t(Rstim, dev), singcutoff, logger)
    frob = float(S[0])
    logger.info("Training stimulus: largest singular value %0.03f" % frob)
    nalphas = alphas * frob if normalpha else alphas
    PVh = _t(Pstim, dev) @ Vh.T
    RF, PF = np.asfortranarray(Rresp), np.asfortranarray(Presp)
    T, P, k = Rresp.shape[0], Presp.shape[0], U.shape[1]
    out = np.empty((len(alphas), Rresp.shape[1]))
    for sl in _blocks(Rresp.shape[1], 8 * (T + 4 * P + k)):
        out[:, sl] = _fit_metric(U, S, PVh, nalphas, _t(RF[:, sl], dev), _t(PF[:, sl], dev), use_corr).cpu().numpy()
    Rcorrs = [out[i] for i in range(len(alphas))]
    _log_alphas(Rcorrs, alphas, corrmin, logger)
    return Rcorrs


def bootstrap_ridge(Rstim, Rresp, alphas, nboots, chunklen, nchunks, dtype=np.single,
                    corrmin=0.2, joined=None, singcutoff=1e-10, normalpha=False, single_alpha=False,
                    use_corr=True, logger=logging.getLogger("ridge_corr"), device=None):
    """ridge.bootstrap_ridge: (weights (N, M), chosen penalty per response (M,), fit metrics (A, M, B))."""
    dev = _device(device)
    nresp, nvox = Rresp.shape
    RF = np.asfortranarray(Rresp)  # contiguous column blocks: no host copy per block and bootstrap
    scores = np.empty((len(alphas), nvox, nboots))
    for bi in counter(range(nboots), countevery=1, total=nboots):
        t0 = time.time()
        logger.info("Bootstrap %d: drawing %d held-out blocks of %d rows" % (bi + 1, nchunks, chunklen))
        heldinds, notheldinds = _split_rows(nresp, chunklen, nchunks)

        # ridge_corr(Rstim[notheldinds], Rstim[heldinds], Rresp[notheldinds], Rresp[heldinds], ...), with the
        # response rows taken on the GPU block by block
        _inner_logger.info("SVD of the training stimulus")
        U, S, Vh = _truncated_svd(_t(Rstim[notheldinds, :], dev), singcutoff, _inner_logger)
        frob = float(S[0])
        _inner_logger.info("Training stimulus: largest singular value %0.03f" % frob)
        nalphas = alphas * frob if normalpha else alphas
        PVh = _t(Rstim[heldinds, :], dev) @ Vh.T
        nh = torch.as_tensor(notheldinds, device=dev)
        hd = torch.as_tensor(heldinds, device=dev)
        P, k = len(heldinds), U.shape[1]
        blocks = _blocks(nvox, 8 * (2 * nresp + 4 * P + k))
        for sl in blocks:
            R = _t(RF[:, sl], dev)
            scores[:, sl, bi] = _fit_metric(U, S, PVh, nalphas, R[nh], R[hd], use_corr).cpu().numpy()
            del R
        _log_alphas(scores[:, :, bi], alphas, corrmin, _inner_logger)
        del U, S, Vh, PVh
        _sync(dev)
        print("[ridge_torch] bootstrap %d/%d: %.1f s, peak allocated so far %.0f MiB (%d x %d stim, %d responses in "
              "%d blocks)" % (bi + 1, nboots, time.time() - t0, _peak_mib(dev), Rstim.shape[0], Rstim.shape[1], nvox,
                              len(blocks)), flush=True)

    # The final weights: every training row, each response with its chosen penalty.
    t0 = time.time()
    U, S, Vh = _svd(_t(Rstim, dev))
    scale = float(S[0])
    logger.info("Full stimulus: largest singular value %0.03f" % scale)
    nalphas = alphas * scale if normalpha else alphas
    valphas = _pick_alphas(scores, alphas, nalphas, joined, single_alpha, logger)
    logger.info("Weights from all %d rows, %d responses" % (nresp, nvox))
    wt = _weights(U, S, Vh, list(nalphas), np.asarray(valphas), lambda sl: _t(RF[:, sl], dev), nvox, dev)
    _sync(dev)
    print("[ridge_torch] final weights: %.1f s, peak allocated so far %.0f MiB" % (time.time() - t0, _peak_mib(dev)),
          flush=True)
    return wt, valphas, scores


def resid_cov(hresp, hstim, wt, device=None):
    """train_EM's noise-model step: resids.T.dot(resids) with resids = hresp - hstim.dot(wt), float64."""
    dev = _device(device)
    resids = _t(hresp, dev) - _t(hstim, dev) @ _t(wt, dev)
    return (resids.T @ resids).cpu().numpy()
