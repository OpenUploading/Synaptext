"""An example plugin: two metrics, one splitter, two controls, one protocol template and one method card.

Its entry points (pyproject.toml) name it `example`, so its contributions are `example:cer.example@1` and so on:
- `synaptext_example_plugin.plugin:plugin` for the core env (`synaptext plugins list`, protocols, compare, zoo);
- `synaptext_example_plugin.controls:CONTROLS` for method envs (`synaptext_sdk.controls`).

This file imports nothing, so a method env, which has no `synaptext`, can import the controls module.
"""
