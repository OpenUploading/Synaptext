"""Input controls at test time for the listening experiments' saved models: E4.1, E4.2, E4.4, E4.6.

A saved model is tested again on its own test split with its input replaced. The input is the tensor the model is
given, [windows, channels, time], after the upstream preprocessing (LibriBrain: the standardised, and for phonemes
the averaged, test windows; brainmagick: the MEG/EEG after its scaler and its rejection of outlier segments, so every
control scores exactly the segments the measured value scored). The model, its weights and the metric are unchanged.

    real           the input as it is: the re-evaluation every job runs first, which must give back the record
    noise          Gaussian noise with each window's own per-channel mean and SD (over time; as E9.1)
    zero           every value 0
    time_shuffle   each channel's samples permuted in time within its window, independently per window and channel:
                   the same values per channel, no temporal structure

Swapping whole windows between test windows of one participant ("shuffled input across windows") is not run: each of
these models scores every window on its own (eval mode, no state across windows), so it equals permuting the
predictions against the labels, which the measured records already hold as their null (LibriBrain: the circular-shift
null; brainmagick: the pairing null). The controls records cite that null as the shuffled-pairing control.

Random draws come from one torch.Generator per (control, seed), on the input's device, in the loader's fixed order
(no shuffling at test), so a control is repeatable on the same card type.

Runs in the families' own envs: brainmagick's is Python 3.8, so keep this file Python 3.8 compatible; torch is
imported inside the functions, so the pure names import without it.
"""

CONTROLS = ("real", "noise", "zero", "time_shuffle")
DEFINITIONS = {
    "real": "the test input as it is (re-evaluation of the saved model)",
    "noise": "Gaussian noise with each test window's own per-channel mean and SD over time, after preprocessing",
    "zero": "an all-zero input after preprocessing",
    "time_shuffle": ("each channel's samples permuted in time within its window, independently per window and "
                     "channel, after preprocessing"),
}
# One seed per control, fixed before any control ran; added to the model's seed.
SEED_OFFSET = {"real": 0, "noise": 1000, "zero": 2000, "time_shuffle": 3000}


def make(control, seed):
    """A function x -> x' for one control, x a float tensor [windows, channels, time]. Its generator is created on
    the first call, on x's device, from seed + SEED_OFFSET[control]."""
    if control not in CONTROLS:
        raise ValueError("unknown input control %r; one of %s" % (control, ", ".join(CONTROLS)))
    state = {"gen": None}

    def gen(x):
        import torch
        if state["gen"] is None:
            g = torch.Generator(device=x.device)
            g.manual_seed(int(seed) + SEED_OFFSET[control])
            state["gen"] = g
        return state["gen"]

    def apply(x):
        import torch
        if x.dim() != 3:
            raise ValueError("input control %s expects [windows, channels, time], got shape %s"
                             % (control, tuple(x.shape)))
        if control == "real":
            return x
        if control == "zero":
            return torch.zeros_like(x)
        if control == "noise":
            mean = x.mean(dim=-1, keepdim=True)
            sd = x.std(dim=-1, unbiased=False, keepdim=True)
            z = torch.randn(x.shape, generator=gen(x), device=x.device, dtype=x.dtype)
            return mean + sd * z
        order = torch.rand(x.shape, generator=gen(x), device=x.device).argsort(dim=-1)
        return x.gather(-1, order)

    return apply


def check():
    """The controls' properties on random input, in the env that runs them (the pipelines run
    `python input_controls.py --check` in brainmagick's and LibriBrain's envs before any evaluation; the core test
    env has no torch). Raises AssertionError on the first property that does not hold."""
    import torch
    g = torch.Generator().manual_seed(0)
    x = torch.randn((4, 3, 4000), generator=g) * torch.tensor([1.0, 3.0, 0.5])[None, :, None] + 2.0
    assert make("real", 7)(x) is x
    z = make("zero", 7)(x)
    assert z.shape == x.shape and z.dtype == x.dtype and not z.any()
    n1, n2, n3 = make("noise", 7)(x), make("noise", 7)(x), make("noise", 8)(x)
    assert n1.shape == x.shape and torch.equal(n1, n2) and not torch.equal(n1, n3)
    assert ((n1.mean(-1) - x.mean(-1)).abs() < 0.1 * x.std(-1)).all()   # 6 standard errors at 4000 samples
    assert ((n1.std(-1) / x.std(-1)) - 1).abs().max() < 0.05
    assert (n1 - x).abs().mean() > 0.5   # not the input
    t1, t2 = make("time_shuffle", 7)(x), make("time_shuffle", 7)(x)
    assert torch.equal(t1, t2) and not torch.equal(t1, x)
    assert torch.equal(t1.sort(-1).values, x.sort(-1).values)   # each window's channel keeps its values
    assert not torch.equal(t1[0, 0], make("time_shuffle", 8)(x)[0, 0])
    try:
        make("noise", 7)(x[0])
        raise AssertionError("a 2-D input was accepted")
    except ValueError:
        pass
    try:
        make("shuffled", 7)
        raise AssertionError("an unknown control was accepted")
    except ValueError:
        pass
    return "input_controls: real, zero, noise, time_shuffle hold their properties (torch %s)" % torch.__version__


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["--check"]:
        raise SystemExit("usage: python input_controls.py --check")
    print(check(), flush=True)
