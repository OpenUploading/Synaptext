"""The plugin registry (docs/plugins.md): what outside packages and TOML registries add to the toolkit, by kind.

    from synaptext.plugins import Plugin, Metric, Splitter, Control
"""
from .api import KINDS, Control, Metric, Plugin, Splitter

__all__ = ["KINDS", "Control", "Metric", "Plugin", "Splitter"]
