"""The LibriBrain dev layer's controls, by the definitions the card names (`pipeline/zoo/libribrain_speech/method.toml`
[controls]); `synaptext_sdk.controls` lists them as built-in controls of this family (docs/plugins.md).

Each takes the role's windows as an indexable sequence (`inputs[i]`, the standardised signal of window i, a torch
tensor) and returns one, lazily, so nothing is computed for a window the loader does not ask for:
- `gauss_clip10@1`: window i replaced by standard Gaussian noise of its shape and dtype, clipped at upstream's +-10,
  from a generator seeded by (NOISE_SEED, the run's seed, i), so a window's noise does not depend on loader order;
- `circshift_half@1`: window i gets the signal of window (i + N // 2) mod N, which keeps the labels' and the signal's
  autocorrelation and pairs every window with signal from far away in the session.
Labels are never touched: dev/evaluate.py pairs the returned signal with the role's own labels.
"""
NOISE_SEED = 20261211
CLIP = 10.0  # upstream's clipping_boundary default (LibriBrainBase)


class Lazy:
    """An indexable sequence of n items, item i computed by get(i) when asked for."""

    def __init__(self, n, get):
        self.n, self.get = n, get

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return self.get(i)


def gauss_clip10(inputs, meta, rng=None):
    seed = int(meta["seed"])

    def noise(i):
        import torch
        x = inputs[i]
        g = torch.Generator().manual_seed(NOISE_SEED * 1_000_003 + seed * 100_003 + i)
        return torch.clamp(torch.randn(tuple(x.shape), generator=g, dtype=x.dtype), -CLIP, CLIP)
    return Lazy(len(inputs), noise)


def circshift_half(inputs, meta=None, rng=None):
    n = len(inputs)
    return Lazy(n, lambda i: inputs[(i + n // 2) % n])
