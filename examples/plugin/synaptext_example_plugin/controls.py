"""The example plugin's controls, for method envs as well: this module imports numpy only, never `synaptext`, so a
method env can load it through the `synaptext_sdk.plugins` entry point (pyproject.toml; docs/plugins.md)."""


def flip_time(inputs, meta, rng):
    """The inputs with the time axis (the last) reversed: the same signal statistics, the order of events gone."""
    return inputs[..., ::-1].copy()


CONTROLS = {"flip_time@1": flip_time}
