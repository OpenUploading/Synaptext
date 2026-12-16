"""What a plugin contributes, by kind (docs/plugins.md, docs/design/extensibility.md §4).

A plugin is a `Plugin` object. An outside package exposes it under the entry point group `synaptext.plugins`:

    [project.entry-points."synaptext.plugins"]
    mylab = "mylab_synaptext:plugin"

The entry point's name is the plugin's name and the prefix of everything it contributes: its metric
`acc_k.mylab@1` is `mylab:acc_k.mylab@1` in a protocol, a record and `synaptext plugins list`. Built-in contributions
have no prefix. A name that is already taken is refused at discovery, never shadowed.

Each kind has one interface and one contract test (synaptext/plugins/contract.py), which `synaptext plugins check`
runs:

  metric     `Metric`: a declaration of `synaptext.unit_stats` (its agg is one of unit_stats.AGGS, so the stats of
             units are sums and the swap and block tests of `synaptext compare` stay valid) and a unit function
             `unit(ref, hyp) -> stats`, plus example pairs the contract test scores.
  splitter   `Splitter`: the item-index column it holds out (`unit`) and `split(values, spec, seed) -> {value: role}`,
             which gives each value of that column one role (train, val or test).
  control    `Control`: `apply(inputs, meta, rng) -> inputs`, an array of the input's shape and dtype that differs
             from it (docs/design/dev-layer.md; the inputs of a whole role, `meta` with the seed and item indices).
  template   a protocol template file (pipeline/protocols/templates/README.md), named by its file name.
  card       a method card directory (pipeline/zoo/<method>/method.toml), named by its directory.

Readers and view builders come with the view builders (X4); until then the readers of `synaptext data add` are the
built-in ones.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

KINDS = ("metric", "splitter", "control", "template", "card")
ROLES = ("train", "val", "test")


@dataclass
class Metric:
    """`decl`: a unit_stats declaration, e.g. {"agg": "ratio"} or {"agg": "corpus_bleu", "order": 2}.
    `unit(ref, hyp)`: one unit's stats vector. `examples`: (ref, hyp) pairs the contract test scores; give some where
    hyp is not ref. `higher_is_better`: the direction `synaptext compare` reads."""
    decl: Dict[str, Any]
    unit: Callable[[Any, Any], List[float]]
    higher_is_better: bool
    examples: Sequence[Tuple[Any, Any]]
    description: str = ""


@dataclass
class Splitter:
    """`unit`: the item-index column whose values are held out (an index column such as `session`, or a grouping
    column such as `block`). `split(values, spec, seed)`: the distinct values -> role; `spec` holds the user's
    options (`fractions`: train, val, test percentages, when given). The same seed gives the same roles."""
    unit: str
    split: Callable[[List[str], Dict[str, Any], int], Dict[str, str]]
    description: str = ""


@dataclass
class Control:
    """`apply(inputs, meta, rng)`: the control's inputs for a whole role. `inputs` is a numpy array, `meta` a dict
    (`seed`, `index`: the items' indices) and `rng` a numpy Generator seeded by the run. A built-in control of a
    method env names its family in `native`: it takes that method's own inputs (synaptext_sdk.controls)."""
    apply: Callable[[Any, Dict[str, Any], Any], Any]
    description: str = ""
    native: str = ""


@dataclass
class Plugin:
    """What one plugin contributes. Names are without the plugin's prefix; paths may be relative to `root`."""
    metrics: Dict[str, Metric] = field(default_factory=dict)
    splitters: Dict[str, Splitter] = field(default_factory=dict)
    controls: Dict[str, Control] = field(default_factory=dict)
    templates: List[Path] = field(default_factory=list)
    cards: List[Path] = field(default_factory=list)
    root: Optional[Path] = None
