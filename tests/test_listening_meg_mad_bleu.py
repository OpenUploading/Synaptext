"""MAD's BLEU-1 (E4.14): the two aggregations and text preparations of families/listening_meg/mad_bleu.py, and the
rescoring step that reads a finished run's saved texts (rescore_mad_bleu.py). Invented sentences only: no data, no
upstream clone, no model. torchmetrics is in MAD's env and not in the core env, so a stand-in that counts its calls
takes its place here, and the test against the real one runs where it is installed (azure_mad_bleu_rescore.sh)."""
import json
import sys
import types
from pathlib import Path

import pytest

from families.listening_meg import mad_bleu as mb
from families.listening_meg import openvocab_scores as sc
from families.listening_meg import rescore_mad_bleu as rs
from families.listening_meg import run_megmasc_openvocab as rm

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]

# (label, prediction). Shared words: 3 of 3 predicted, then 2 ("a", "the") of 8, against labels of 3 and 8 words.
PAIRS = [("The cat sat.", "the cat sat"), ("A long walk by the river at noon", "A dog ran in the park on Monday!")]
CORPUS, SENTENCE_MEAN = 5 / 11, (3 / 3 + 2 / 8) / 2


def write_pairs(path, pairs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"pred": p, "label": x}) + "\n" for x, p in pairs))
    return path


@pytest.fixture
def calls(monkeypatch):
    """Stand-ins for torch and torchmetrics.text.BLEUScore(1); the list holds the number of pairs of each call."""
    seen = []

    class BLEUScore:
        def __init__(self, n_gram):
            assert n_gram == 1

        def __call__(self, preds, target):
            assert all(isinstance(p, str) for p in preds) and all(isinstance(t, list) and len(t) == 1 for t in target)
            seen.append(len(preds))
            return sc.bleu1([t[0].split() for t in target], [p.split() for p in preds])

    torch = types.SimpleNamespace(tensor=list, mean=lambda x: sum(x) / len(x))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torchmetrics", types.ModuleType("torchmetrics"))
    monkeypatch.setitem(sys.modules, "torchmetrics.text", types.SimpleNamespace(BLEUScore=BLEUScore))
    return seen


def test_the_two_aggregations_differ_on_two_sentences(tmp_path, calls):
    got = mb.score_file(write_pairs(tmp_path / "a.jsonl", PAIRS))
    assert got["n_pairs"] == 2
    for prep in ("notebook", "evaluation"):
        assert got[prep]["corpus"] == pytest.approx(CORPUS)                   # 0.4545: every word counts once
        assert got[prep]["sentence_mean"] == pytest.approx(SENTENCE_MEAN)     # 0.6250: every sentence counts once
    assert calls == [2, 1, 1] * 2                                              # corpus: one call on the whole list


def test_real_torchmetrics_gives_the_same_two_values(tmp_path):
    pytest.importorskip("torchmetrics")
    path = write_pairs(tmp_path / "a.jsonl", PAIRS)
    got = mb.score_file(path)
    pure = rs.pure_python(path)
    assert got["notebook"] == pytest.approx({"corpus": CORPUS, "sentence_mean": SENTENCE_MEAN}, abs=1e-6)
    assert got["evaluation"] == pytest.approx({"corpus": CORPUS, "sentence_mean": SENTENCE_MEAN}, abs=1e-6)
    assert pure == pytest.approx(got["notebook"], abs=1e-6)
    # a prediction shorter than its label (brevity penalty), an empty one, and one with no shared word
    path = write_pairs(tmp_path / "b.jsonl", [("the cat sat on it", "the cat"), ("a dog", ""), ("a dog", "two birds")])
    assert rs.pure_python(path) == pytest.approx(mb.score_file(path)["notebook"], abs=1e-6)
    out = mb.score_files(Path(sys.executable), [path, path])                   # as the core env starts it
    assert out["scores"][0] == out["scores"][1] == mb.score_file(path) and out["env"]["torchmetrics"]


def test_the_text_preparations_are_upstreams():
    text = " It's 3 o'clock, Zoë! "
    assert mb.notebook_text(text) == "its 3 oclock zo"          # repeat_result.ipynb keeps digits and strips
    assert mb.evaluation_text(text) == " its  oclock zo "       # evaluation.py keeps letters and spaces only


def test_a_record_names_both_quantities():
    f = mb.fields({"n_pairs": 2, "notebook": {"corpus": 0.1, "sentence_mean": 0.2},
                   "evaluation": {"corpus": 0.3, "sentence_mean": 0.4}})
    assert f["bleu1_corpus_notebook"] == 0.1 and f["bleu1_sentence_mean_upstream"] == 0.4
    assert set(mb.WHAT) == {"bleu1_corpus_notebook", "bleu1_sentence_mean_upstream"} == set(f) - {"torchmetrics_bleu1"}
    s = mb.summary({k: {"real": f, "noise": f} for k in ("42", "43")}, ["42", "43"])
    assert s["bleu1_corpus_notebook"] == {"seeds": {"42": 0.1, "43": 0.1}, "mean": 0.1, "seed_sd": 0.0}
    assert set(s) == {p + k for p in ("", "noise_input_") for k in mb.WHAT}


def test_the_scorer_runs_by_path_under_the_given_python(tmp_path):
    fake = tmp_path / "python"
    fake.write_text('#!/bin/sh\necho "$@" > "$(dirname "$0")/argv"\necho a library notice\n'
                    'echo \'{"env": {}, "scores": [{"n_pairs": 1}]}\'\n')
    fake.chmod(0o755)
    assert mb.score_files(fake, [Path("x.jsonl")]) == {"env": {}, "scores": [{"n_pairs": 1}]}
    assert (tmp_path / "argv").read_text().split() == ["-I", str(Path(mb.__file__).resolve()), "x.jsonl"]
    fake.write_text("#!/bin/sh\necho no torchmetrics here >&2\nexit 3\n")
    with pytest.raises(SystemExit, match="exited 3 .*no torchmetrics here"):
        mb.score_files(fake, [Path("x.jsonl")])


# ---- the rescoring step ----------------------------------------------------------------------------------------------

LABELS = [x for x, _ in PAIRS] + ["Lanterns hung over the quiet harbour"]
PREDS = {"real": ["the cat sat", "A dog ran in the park on Monday!", "the harbour was quiet"],
         "noise": ["the the the", "a kite", "the quiet the"]}


def in_process(python, paths, env=None):
    """mad_bleu.score_files without torchmetrics: the pure-Python scorer on both preparations."""
    scores = []
    for path in paths:
        preds, labels = mb.read_texts(path)
        row = {"n_pairs": len(preds)}
        for name, clean in mb.PREPARATIONS.items():
            p, x = ([clean(t).split() for t in side] for side in (preds, labels))
            row[name] = {"corpus": sc.bleu1(x, p),
                         "sentence_mean": sum(sc.bleu1_sentence(r, h) for r, h in zip(x, p)) / len(p)}
        scores.append(row)
    return {"env": {"torchmetrics": "stand-in"}, "scores": scores}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """(the source record, its job state, upstream's final_result.jsonl) of a three-seed run in miniature."""
    monkeypatch.setattr(mb, "score_files", in_process)
    state = tmp_path / "state"
    per_seed = {}
    for i, s in enumerate(rm.SEEDS):
        per_seed[str(s)] = {"files": {}}
        for cond, preds in PREDS.items():
            rel = f"listening_meg/megmasc_openvocab/mad/r/seed{s}/results/{cond}.jsonl"
            preds = preds[:2] + [preds[2] + " by the sea" * i]                 # the seeds differ
            path = write_pairs(state / "runs" / rel, list(zip(LABELS, preds)))
            score, = in_process(None, [path])["scores"]
            per_seed[str(s)]["files"][cond] = f"/node/scratch/runs/{rel}"      # the path on the run's node
            per_seed[str(s)][cond] = {"n_pairs": 3, "bleu1": rs.bench_corpus(path),
                                      "upstream_own_metrics": {"bleu-1": score["evaluation"]["sentence_mean"]}}
    final = write_pairs(tmp_path / "clone" / "final_result.jsonl", PAIRS)
    monkeypatch.setattr(rs, "FINAL_RESULT_BLOB", rs.git_blob_id(final))
    monkeypatch.setattr(rs, "NOTEBOOK_SAVED", round(CORPUS, 4))                 # the invented file's own value
    source = {"run_id": "20261218T000000Z-mad", "bench_commit": "abc1234", "experiment": "E4.14", "seeds": [42, 43, 44],
              "n_seeds": 3, "n_test_units": 3, "n_participants": 2, "subjects": ["sub-01", "sub-02"],
              "device": "cuda", "gpu": {"42": {"train": {"gpu_name": "card"}}}, "wall_secs": 100, "per_seed": per_seed}
    return source, state, final


def test_the_rescoring_record_compares_the_corpus_value_and_holds_no_text(run, tmp_path, monkeypatch, capsys):
    source, state, final = run
    src = tmp_path / "20261218T000000Z-mad.json"
    src.write_text(json.dumps(source))
    got = {}

    def fake(family, method, run_id, payload):
        got.update(payload, _id=run_id, _dir=f"{family}/{method}")
        return Path("/nonexistent") / f"{run_id}.json"

    monkeypatch.setattr(rs, "write_record", fake)
    assert rs.main(["--state", str(state), "--python", "/env/bin/python", "--final-result", str(final),
                    "--source", str(src)]) == 0
    assert got["_dir"] == "listening_meg/mad_megmasc_story" and got["_id"].endswith("Z-mad-bleu-rescore")
    assert got["rescored_from"] == "20261218T000000Z-mad"                      # the run id, and its record beside it
    assert got["rescored_record"] == {"path": "results/listening_meg/mad_megmasc_story/20261218T000000Z-mad.json",
                                      "sha256": rm.sha256_file(src), "bench_commit": "abc1234"}
    s = got["summary"]
    corpus = [got["per_seed"][k]["real"]["bleu1_corpus_notebook"] for k in ("42", "43", "44")]
    assert len(set(corpus)) == 3 and s["bleu1_corpus_notebook"]["mean"] == pytest.approx(sum(corpus) / 3)
    assert s["bleu1_corpus_notebook"]["mean"] != pytest.approx(s["bleu1_sentence_mean_upstream"]["mean"], abs=0.01)
    row, = got["comparison"]
    assert row["target_id"] == "mad-megmasc-story-bleu1-corpus" and row["metric"] == "bleu1_corpus_notebook"
    assert row["measured"] == round(s["bleu1_corpus_notebook"]["mean"], 4) and row["seed_sd_points"] > 0
    assert got["n_participants"] == 2 and got["seeds"] == [42, 43, 44]
    assert got["device"] == "cuda" and got["gpu"] == source["gpu"] and got["aggregate"]["device"] == "cpu"
    saved = got["checks"]["final_result_notebook"]
    assert saved["expected"] == 0.4545 and saved["difference"] == pytest.approx(abs(CORPUS - 0.4545))
    theirs = got["upstream_final_result"]
    assert theirs["bleu1_corpus_notebook"] == pytest.approx(CORPUS)
    assert theirs["torchmetrics_bleu1"]["notebook"]["sentence_mean"] == pytest.approx(SENTENCE_MEAN)
    assert not {"wall_secs", "invocations"} & set(got)                         # no run time: nothing was trained
    assert got["per_seed"]["42"]["files"]["real"]["path"].startswith("runs/listening_meg/megmasc_openvocab/mad/")
    shown = json.dumps(got) + capsys.readouterr().out
    for word in ("cat sat", "river", "Lanterns", "harbour", "Monday", "kite"):
        assert word not in shown


def test_the_rescoring_stops_when_the_texts_are_not_the_runs(run, monkeypatch):
    source, state, final = run

    def changed(**real):
        doc = json.loads(json.dumps(source))
        doc["per_seed"]["43"]["real"].update(real)
        return doc

    args = (state, Path("/env/bin/python"), final)
    with pytest.raises(SystemExit, match="seed 43 real: 3 pairs in .*, 4 in the record"):
        rs.rescore(changed(n_pairs=4), *args)
    with pytest.raises(SystemExit, match=r"\(bench_corpus_bleu1: .*no record written"):
        rs.rescore(changed(bleu1=0.5), *args)
    with pytest.raises(SystemExit, match=r"\(upstream_bleu-1: .*no record written"):
        rs.rescore(changed(upstream_own_metrics={"bleu-1": float("nan")}), *args)
    with pytest.raises(SystemExit, match="not a full E4.14 run"):
        rs.rescore({**source, "seeds": [42]}, *args)
    for other in (0.4544, float("nan")):                                       # not what the notebook's output says
        with monkeypatch.context() as m:
            m.setattr(rs, "NOTEBOOK_SAVED", other)
            with pytest.raises(SystemExit, match="final_result.jsonl scores 0.454545 .*no record written"):
                rs.rescore(source, *args)
    final.write_text(final.read_text() + "\n")
    with pytest.raises(SystemExit, match="not the file of NeuSpeech/MAD-MEG2text@aec547d"):
        rs.rescore(source, *args)


def test_a_file_outside_the_runs_folder_is_refused(tmp_path):
    assert rs.in_state("/node/scratch/runs/a/b.jsonl", tmp_path) == tmp_path / "runs" / "a" / "b.jsonl"
    for bad in ("/node/scratch/a/b.jsonl", "/node/runs/../secret"):
        with pytest.raises(SystemExit, match="not a path under a runs folder"):
            rs.in_state(bad, tmp_path)


def test_the_step_reads_the_committed_run_and_the_figure_keeps_reading_the_run_records():
    src = json.loads(rs.SOURCE.read_text())
    assert src["run_id"] == "20261218T124207Z-mad" and src["seeds"] == list(rm.SEEDS)
    assert (rs.NOTEBOOK_SAVED, rs.NOTEBOOK_TOL) == (0.0694, 5.1e-5) and set(rs.COPIED) <= set(src)
    for s in src["per_seed"].values():
        for cond in rs.CONDITIONS:
            assert rs.in_state(s["files"][cond], Path("/s")).parts[:4] == ("/", "s", "runs", "listening_meg")
    step = (REPO / "families/listening_meg/azure_mad_bleu_rescore.sh").read_text()
    assert "\n# az-input megmasc-openvocab-mad2\n# az-no-sync\n" in step and "AZ_IN_megmasc_openvocab_mad2" in step
    # the rescoring record is newer than the run's and has no controls: the README figure's panel is drawn from the
    # records whose file name ends in -mad.json
    panels = tomllib.loads((REPO / "pipeline/figure.toml").read_text())["panel"]
    panel, = [p for p in panels if p.get("experiment") == "E4.14"]
    assert panel["tag"] == "mad" and rs.SOURCE.name.endswith("-mad.json")
