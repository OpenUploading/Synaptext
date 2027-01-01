"""The example plugin's contributions for the core env, as one Plugin (the `synaptext.plugins` entry point)."""
import random
from pathlib import Path

from synaptext.plugins import Control, Metric, Plugin, Splitter
from synaptext.unit_stats import edit_distance

from .controls import flip_time, shuffle_channels

HERE = Path(__file__).resolve().parent


def cer_unit(ref, hyp):
    """Character error rate as a ratio: [character edit distance, reference characters]. Its stats are sums over
    units, as every unit_stats aggregate's are, so `synaptext compare` can pool and resample them."""
    return [edit_distance(list(hyp), list(ref)), len(ref)]


def wer_unit(ref, hyp):
    """Word error rate as a ratio: [word edit distance, reference words]. Its stats are sums over
    units, as every unit_stats aggregate's are, so `synaptext compare` can pool and resample them."""
    ref_words, hyp_words = ref.split(), hyp.split()
    return [edit_distance(hyp_words, ref_words), len(ref_words)]


def by_block(values, spec, seed):
    """Whole blocks, in a seeded order: the last ones to test and val by the given fractions (default 60,20,20), or
    the blocks named in spec["test"] and spec["val"]."""
    if spec.get("test"):
        test, val = set(spec["test"]), set(spec.get("val", ()))
        return {v: "test" if v in test else "val" if v in val else "train" for v in values}
    order = sorted(values)
    random.Random(seed).shuffle(order)
    train_pct, val_pct, _ = spec.get("fractions", (60, 20, 20))
    n_train = max(1, round(len(order) * train_pct / 100))
    n_val = max(1, round(len(order) * val_pct / 100))
    return {v: "train" if i < n_train else "val" if i < n_train + n_val else "test" for i, v in enumerate(order)}


TEXT = [("the cat sat", "the bat sat"), ("hello", "hello"), ("abc", "xyz")]
WORDS = [("the cat sat", "the bat sat"), ("hello world", "hello world"), ("one two three", "one three")]

plugin = Plugin(
    metrics={
        "cer.example@1": Metric({"agg": "ratio"}, cer_unit, False, TEXT, "character error rate"),
        "wer.example@1": Metric({"agg": "ratio"}, wer_unit, False, WORDS, "word error rate"),
    },
    splitters={"block@1": Splitter("block", by_block, "whole blocks (the dataset's `block` column)")},
    controls={
        "flip_time@1": Control(flip_time, "the time axis reversed"),
        "shuffle_channels@1": Control(shuffle_channels, "the channel order permuted"),
    },
    templates=[HERE / "templates" / "sentences-cer@1.toml"],
    cards=[HERE / "cards" / "example_cer"],
)
