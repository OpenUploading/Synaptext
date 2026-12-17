"""ezmsg.eeg.eegmessage for Angrick et al. 2024 (E10.2): the one class its code imports from ezmsg's eeg extension.

The authors ran ezmsg 3.0.0 with its eeg extension, installed from a local copy; neither was released. The bench uses
ezmsg 3.1.0, the first public release, which keeps 3.0's Message API (a frozen dataclass made by its metaclass) as a
deprecated alias. setup.sh installs this file as ezmsg/eeg/eegmessage.py beside the authors' scripts; ezmsg is a
namespace package, so `from ezmsg.eeg.eegmessage import TimeSeriesMessage` finds it there.

What the authors' code needs of the class (local/units.py, decode_online.py): keyword construction with `data` and `fs`,
a `time_dim` field (BinaryLogger), subclassing with extra optional fields (ClosedLoopMessage: received_at,
previous_frames), and dataclasses.replace() with new data, fs and those fields. Nothing else is read from it.
"""

import numpy as np

import ezmsg.core as ez


class TimeSeriesMessage(ez.Message):
    """A block of samples: data is time x channels (time_dim 0), sampled at fs Hz."""

    data: np.ndarray
    fs: float
    time_dim: int = 0
