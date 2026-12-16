"""The GPU fit of E10.1 (Verwoert et al. 2022): PCA and linear regression in float64 torch.

Upstream's reconstruction_minimal.py fits, in each of its 10 folds, sklearn's PCA() on the z-scored training
features and LinearRegression() on the first 50 components. The bench fits no model on CPU (docs/protocol.md §2), so
patches/0001 sends that step here, and setup.sh copies this file next to the patched script. The steps are the same:

- PCA: the SVD of the training features centred on their mean, as sklearn's PCA does. The explained-variance ratio of
  the first `num_comps` components is the sum of their squared singular values over the sum of all of them.
- Projection: like upstream, np.dot(data, components[:num_comps].T), without subtracting the PCA mean. (The training
  data were z-scored on their own mean just before, so that mean is zero up to rounding; the test data keep their
  offset, as upstream's do.)
- Regression: ordinary least squares with an intercept, as LinearRegression(fit_intercept=True): the coefficients
  from the centred training components and targets, the intercept from their means.

Predictions do not depend on the signs or the basis of the components, only on the subspace they span, so the
sign convention of sklearn's svd_flip is not needed. families/intracranial/verwoert_equivalence.py compares this
fit with upstream's CPU fit on a slice of the data.

pca_ols_fold is what the patched script calls. pca_project and ols_predict are its two steps, which the controls of
run_e101.py also use: a fold's projection is computed once, then the regression is solved for many target matrices
at once (the shift null), every target column on its own, as LinearRegression does.
"""

import os

import numpy as np

DEVICE_ENV = "INTRACRANIAL_DEVICE"   # default "cuda"


def require_cuda(script):
    """Exit non-zero unless a CUDA device is set and torch sees one, so no fit falls back to CPU."""
    import torch
    device = os.environ.get(DEVICE_ENV, "cuda")
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise SystemExit(f"{script}: refusing to run on CPU (every model fit runs on a GPU; see "
                         f"families/intracranial/SPEC.md): needs {DEVICE_ENV}=cuda[:N] and a CUDA device; "
                         f"{DEVICE_ENV}={device!r}, torch.cuda.is_available()={torch.cuda.is_available()}")
    return device


def device():
    import torch
    return torch.device(os.environ.get(DEVICE_ENV, "cuda"))


def as_tensor(a):
    """A float64 tensor on the fit's device."""
    import torch
    if isinstance(a, torch.Tensor):
        return a.to(device=device(), dtype=torch.float64)
    return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device())


def pca_fit(train_x, num_comps):
    """PCA fitted on train_x, as sklearn's: (the first num_comps components, their explained-variance ratio)."""
    import torch
    x = as_tensor(train_x)
    xc = x - x.mean(dim=0, keepdim=True)
    _, s, vh = torch.linalg.svd(xc, full_matrices=False)
    var = s ** 2
    return vh[:num_comps, :], (var[:num_comps].sum() / var.sum()).item()


def pca_project(train_x, test_x, num_comps):
    """PCA fitted on train_x: (train components, test components, explained-variance ratio)."""
    comps, ratio = pca_fit(train_x, num_comps)
    return as_tensor(train_x) @ comps.T, as_tensor(test_x) @ comps.T, ratio   # as upstream: no centring first


def ols_predict(zt, train_y, zs):
    """Least squares with an intercept on (zt, train_y), as LinearRegression; predictions for zs. Every column of
    train_y is a target of its own."""
    import torch
    y = as_tensor(train_y)
    zm, ym = zt.mean(dim=0, keepdim=True), y.mean(dim=0, keepdim=True)
    coef = torch.linalg.lstsq(zt - zm, y - ym).solution          # (num_comps, n_targets)
    return zs @ coef + (ym - zm @ coef)


def pca_ols_fold(train_x, train_y, test_x, num_comps):
    """One fold: (predicted test targets, explained-variance ratio of the first num_comps components), as numpy."""
    zt, zs, ratio = pca_project(train_x, test_x, num_comps)
    return ols_predict(zt, train_y, zs).cpu().numpy(), ratio


def pearson_columns(a, b):
    """Pearson r of each column of a with the same column of b (torch, float64); NaN where a column is constant."""
    import torch
    a, b = as_tensor(a), as_tensor(b)
    a = a - a.mean(dim=0, keepdim=True)
    b = b - b.mean(dim=0, keepdim=True)
    den = torch.sqrt((a * a).sum(dim=0) * (b * b).sum(dim=0))
    return torch.where(den > 0, (a * b).sum(dim=0) / den, torch.full_like(den, float("nan")))
