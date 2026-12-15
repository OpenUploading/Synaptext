"""E4.5: checks of patches/brainmagick_03_e45_controls.diff, the two controls it adds to brainmagick's bm/dataset.py
(ShuffledPairing, hold_out_subjects), the MEG scalers of held-out recordings (bm/norm.py BatchScaler.fit_meg) and the
config keys.

    python check_e45_patch.py <patched brainmagick worktree> <expected.json>     (envs/listening_meg_bm, Python 3.8)

Run on the node before any E4.5 training (run_e45_brainmagick --stage check-patch writes expected.json from
run_brainmagick.VARIANTS): the patched module itself on small fake datasets, then Hydra composes brainmagick's config
with each variant's overrides and must give the values the variant means. Exits non-zero on the first failure.
The fake-dataset checks also run in the core env's tests on the functions as the diff adds them
(tests/test_listening_meg_e45.py), with a stand-in for torch's ConcatDataset. Keep this file Python 3.8 compatible
and free of imports at module level beyond the standard library.
"""
import json
import sys
from pathlib import Path


class FakeItem:
    """What SegmentBatch offers ShuffledPairing: fields and replace()."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def replace(self, **kw):
        d = dict(self.__dict__)
        d.update(kw)
        return FakeItem(**d)


class FakeRecording:
    def __init__(self, subject_uid):
        self.subject_uid = subject_uid


class FakeSegments:
    """A SegmentDataset of n examples, each tagged (tag, index); _get_feature as SegmentDataset's."""

    def __init__(self, tag, n, subject="01"):
        self.tag, self.n, self.recording = tag, n, FakeRecording(subject)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        f, m, e = self._get_feature(i)
        return FakeItem(meg=(self.tag, i), features=f, features_mask=m, _event_lists=[e])

    def _get_feature(self, i):
        return ("f", self.tag, i), ("m", self.tag, i), ("e", self.tag, i)


def check_shuffled_pairing(ShuffledPairing, ConcatDataset):
    parts = [FakeSegments(t, n) for t, n in (("a", 3), ("b", 5), ("c", 4))]
    base = ConcatDataset(parts)
    order = [(p.tag, i) for p in parts for i in range(len(p))]
    sp = ShuffledPairing(base, 7)
    assert len(sp) == len(order) == 12
    perm = [int(j) for j in sp.permutation]
    assert sorted(perm) == list(range(12)) and perm != list(range(12)), perm
    for i in range(12):
        it = sp[i]
        assert it.meg == order[i], (i, it.meg)                       # the brain segment stays
        src = order[perm[i]]                                         # the features are another example's
        assert (it.features, it.features_mask, it._event_lists) == (("f",) + src, ("m",) + src, [("e",) + src]), i
    assert sp[-1].meg == order[-1]
    assert sorted(sp[i].features for i in range(12)) == sorted(("f",) + o for o in order)   # each feature once
    assert [int(j) for j in ShuffledPairing(base, 7).permutation] == perm                   # fixed by the seed
    assert [int(j) for j in ShuffledPairing(base, 8).permutation] != perm


def check_hold_out(hold_out_subjects):
    def split(subs):
        return [FakeSegments("%s-%d" % (s, k), 1, s) for k, s in enumerate(subs)]
    test, valid, train = split(["01", "02", "03"]), split(["01", "02", "03"]), split(["01", "02", "03", "03"])
    t, v, tr, sc = hold_out_subjects([test, valid, train], ["02"])
    assert [d.recording.subject_uid for d in t] == ["02"]
    assert [d.recording.subject_uid for d in v] == ["01", "03"]
    assert [d.recording.subject_uid for d in tr] == ["01", "03", "03"]
    assert [d.tag for d in sc] == ["02-1"]          # the held subject's train-split recording: scaler only
    for bad in (["04"], ["01", "02", "03"]):
        try:
            hold_out_subjects([test, valid, train], bad)
        except ValueError:
            continue
        raise AssertionError("hold_out_subjects accepted %s" % bad)


class FakeBatch:
    def __init__(self, meg, recording_index):
        self.meg, self.recording_index = meg, recording_index


def check_fit_meg(BatchScaler, torch):
    """fit_meg fits a MEG scaler for each recording its loaders hold, from at most n_samples_per_recording samples
    per loader, and leaves the scalers fit() made (and the feature scalers) alone."""
    sc = BatchScaler.__new__(BatchScaler)   # no features builder needed: fit_meg touches the MEG scalers only
    sc.n_samples_per_recording, sc.device, sc.meg_scalers, sc.feature_scalers = 4, "cpu", {5: "fit() made this"}, {}
    gen = torch.Generator().manual_seed(0)

    def loader(rec, scale, n_batches):
        return [FakeBatch(scale * torch.randn(2, 3, 10, generator=gen), torch.tensor([rec, rec]))
                for _ in range(n_batches)]
    sc.fit_meg([loader(7, 1.0, 5), loader(8, 100.0, 1)])
    assert sorted(sc.meg_scalers) == [5, 7, 8] and sc.meg_scalers[5] == "fit() made this" and sc.feature_scalers == {}
    x = 100.0 * torch.randn(3, 10, generator=gen)
    y7, y8 = sc.meg_scalers[7].transform(x.t()).t(), sc.meg_scalers[8].transform(x.t()).t()
    assert float(y8.abs().mean()) < float(y7.abs().mean()) / 10, "each recording has its own scale"
    try:
        sc.fit_meg([loader(7, 1.0, 1)])
    except AssertionError:
        return
    raise AssertionError("fit_meg replaced the scaler of a recording that had one")


def check_config(worktree, expected):
    """Hydra composes bm/conf/config.yaml with model=clip_conv and each variant's overrides; the keys the variant
    sets must come out as `expected` says (strings stay strings: participant uids such as '01')."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    conf = str(Path(worktree) / "bm" / "conf")
    GlobalHydra.instance().clear()
    try:
        ctx = initialize_config_dir(config_dir=conf, version_base="1.1")
    except TypeError:   # hydra 1.1 has no version_base
        ctx = initialize_config_dir(config_dir=conf)
    with ctx:
        base = compose(config_name="config", overrides=["model=clip_conv"])
        assert base.dset.shuffle_pairing_seed == -1 and list(base.dset.test_subjects) == [], "defaults"
        assert base.simpleconv.subject_layers is True, "clip_conv has the per-participant layer"
        for name, v in expected.items():
            cfg = compose(config_name="config", overrides=["model=clip_conv"] + v["overrides"])
            for key, want in v["values"].items():
                got = OmegaConf.to_container(OmegaConf.select(cfg, key), resolve=True) \
                    if OmegaConf.is_config(OmegaConf.select(cfg, key)) else OmegaConf.select(cfg, key)
                assert got == want and type(got) is type(want), (name, key, got, want)
            print("check_e45_patch: %s composes to %s" % (name, json.dumps(v["values"])), flush=True)


def main(argv):
    worktree, expected = argv[0], json.loads(Path(argv[1]).read_text())
    sys.path.insert(0, worktree)
    import inspect
    import torch
    from torch.utils.data import ConcatDataset
    from bm import dataset, norm
    check_shuffled_pairing(dataset.ShuffledPairing, ConcatDataset)
    check_hold_out(dataset.hold_out_subjects)
    check_fit_meg(norm.BatchScaler, torch)
    params = inspect.signature(dataset.get_datasets).parameters
    assert params["shuffle_pairing_seed"].default == -1 and params["test_subjects"].default is None
    check_config(worktree, expected)
    print("check_e45_patch: ok (%s)" % dataset.__file__, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
