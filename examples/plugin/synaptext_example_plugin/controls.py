"""The example plugin's controls, for method envs as well: this module imports numpy only, never `synaptext`, so a
method env can load it through the `synaptext_sdk.plugins` entry point (pyproject.toml; docs/plugins.md)."""


def flip_time(inputs, meta, rng):
    """The inputs with the time axis (the last) reversed: the same signal statistics, the order of events gone."""
    return inputs[..., ::-1].copy()


def shuffle_channels(inputs, meta, rng):
    """The inputs with the channel axis (the one before time) permuted, the same way for every item: each channel
    keeps its signal, but the channels are no longer in the order the decoder expects. An order that changes nothing is
    drawn again, so a recording of more than one channel always comes back permuted."""
    channels = inputs.shape[-2]
    order = rng.permutation(channels)
    while channels > 1 and list(order) == list(range(channels)):
        order = rng.permutation(channels)
    return inputs[..., order, :]


CONTROLS = {"flip_time@1": flip_time, "shuffle_channels@1": shuffle_channels}
