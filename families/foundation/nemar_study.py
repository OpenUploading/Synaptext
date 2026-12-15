"""`Brennan2019Nemar`: NeuralFetch's Brennan2019Hierarchical on the bench's layout of NEMAR nm000180 (E9.3;
families/foundation/SPEC.md §6, "E9.3 in detail"). Imported by nb_driver.py inside envs/foundation_ubm.

Only what differs is overridden: the recordings it yields (those whose header is in the layout, which must be the 31
NEMAR has) and the count its StudyInfo states. The class name is the study's folder under DATA_DIR. No file of
NeuralFetch is changed.

The class is defined at module level, not inside a function: NeuralSet prepares extractors in worker processes and
pickles the study, and a class pickles by reference (module and name), which a function's local class has none of.
Importing this module registers the study in NeuralSet's registry, as every Study subclass does.
"""
from __future__ import annotations

import typing

from neuralfetch.studies.brennan2019hierarchical import Brennan2019Hierarchical

NAME = "Brennan2019Nemar"
RECORDINGS = 31   # the loader's 33 less S04 and S16, which NEMAR nm000180 does not hold


class Brennan2019Nemar(Brennan2019Hierarchical):
    _info: typing.ClassVar = Brennan2019Hierarchical._info.model_copy(
        update={"num_timelines": RECORDINGS, "num_subjects": RECORDINGS})   # a class variable, as on the parent

    def _download(self, overwrite: bool = False) -> None:
        raise RuntimeError("Brennan2019Nemar downloads nothing: lay NEMAR nm000180 out with "
                           "`bash families/foundation/setup.sh prepare E9.3`")

    def iter_timelines(self):
        for tl in super().iter_timelines():
            if (self.path / "download" / f"{tl['subject']}.vhdr").is_file():
                yield tl
