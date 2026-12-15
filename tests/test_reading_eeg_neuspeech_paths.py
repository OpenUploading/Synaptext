"""NeuSpeech/EEG-To-Text reads its v1 pickles through upstream_shim's path map, not a patch: the same files.

The measured E2.4 and E2.5 runs used a patch that rewrote the four pickle paths in train_decoding.py and
eval_decoding.py to `os.path.join(os.path.expanduser('~'), 'datasets/ZuCo/<task>/pickle/<task>-dataset.pickle')`.
The shim now leaves the scripts as they are and maps those four paths when they are opened. These tests show that
both ways read the same files and load the same objects:

- the map itself (no upstream code needed);
- the upstream scripts' own loading code, taken from the pristine files at the pinned commit and run on fixture
  pickles twice: as written, under the shim's map, and with the four path literals replaced by the patch's
  expressions. Needs the two files: SYNAPTEXT_NEUSPEECH_SRC (tests/neuspeech_paths_azure.sh clones them; set, the
  test must run) or the workspace's pristine clone; skipped otherwise. While the patch file is still in the tree,
  the test also applies it and checks that it makes exactly those replacements.
"""
import ast
import builtins
import os
import pickle
import subprocess
from pathlib import Path

import pytest

from families.reading_eeg import upstream_shim as shim

REPO = Path(__file__).resolve().parents[1]
PATCH = REPO / "families" / "reading_eeg" / "patches" / "neuspeech_pickle_paths.diff"
SCRIPTS = ("train_decoding.py", "eval_decoding.py")
TASKS = {  # NeuSpeech's path -> the task directory of the pickle the patch read instead
    "/data/johj/ZuCo_data/task1-SR/task1_source.pkl": "task1-SR",
    "/data/johj/ZuCo_data/task2-NR/task2_source.pkl": "task2-NR",
    "/data/johj/ZuCo_data/task3-TSR/task3_source.pkl": "task3-TSR",
    "/data/johj/ZuCo_data/task2-NR-2.0/taskNRv2_source.pkl": "task2-NR-2.0",
}


def patched_expression(task):
    """The expression the patch put in place of a path literal."""
    return "os.path.join(os.path.expanduser('~'), 'datasets/ZuCo/%s/pickle/%s-dataset.pickle')" % (task, task)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A stand-in HOME with one small pickle per task, as setup.sh prepares them for the runs."""
    h = tmp_path / "home"
    for task in TASKS.values():
        d = h / "datasets" / "ZuCo" / task / "pickle"
        d.mkdir(parents=True)
        with open(d / f"{task}-dataset.pickle", "wb") as f:
            pickle.dump({"ZAB": [{"content": f"a sentence of {task}"}, None]}, f)
    monkeypatch.setenv("HOME", str(h))
    return h


@pytest.fixture
def opened(monkeypatch):
    """builtins.open records the real path of every file opened, and is restored afterwards (the shim's map too)."""
    real, seen = builtins.open, []

    def recording(file, *a, **kw):
        f = real(file, *a, **kw)
        if isinstance(file, (str, os.PathLike)):
            seen.append(os.path.realpath(file))
        return f

    monkeypatch.setattr(builtins, "open", recording)
    return seen


def test_the_map_gives_the_patched_paths_and_nothing_else(home):
    assert shim.NEUSPEECH_PICKLES == TASKS
    for path, task in TASKS.items():
        want = eval(patched_expression(task), {"os": os})  # noqa: S307 - our own constant expression
        assert shim.pickle_path(path) == want
        assert want == str(home / "datasets/ZuCo" / task / "pickle" / f"{task}-dataset.pickle")
    for other in ("/data/johj/ZuCo_data/task1-SR/other.pkl", "relative/task1_source.pkl", 3, Path("/x")):
        assert shim.pickle_path(other) is other


def test_open_reads_the_mapped_file(home, opened):
    shim.map_pickle_paths()
    for path, task in TASKS.items():
        with open(path, "rb") as f:
            assert pickle.load(f)["ZAB"][0]["content"] == f"a sentence of {task}"
    assert opened == [str((home / "datasets/ZuCo" / t / "pickle" / f"{t}-dataset.pickle").resolve())
                      for t in TASKS.values()]


def upstream_src():
    env = os.environ.get("SYNAPTEXT_NEUSPEECH_SRC")
    if env:
        assert all((Path(env) / s).is_file() for s in SCRIPTS), f"SYNAPTEXT_NEUSPEECH_SRC={env} lacks {SCRIPTS}"
        return Path(env)
    root = os.environ.get("SYNAPTEXT_ROOT")
    src = Path(root, "upstream", "NeuSpeech__EEG-To-Text") if root else None
    if src is None or not all((src / s).is_file() for s in SCRIPTS):
        pytest.skip("the pristine NeuSpeech/EEG-To-Text clone is not here (tests/neuspeech_paths_azure.sh)")
    return src


def loading_code(tree):
    """The `__main__` block's statements from `whole_dataset_dicts = []` through the last `if '...' in task_name`."""
    main = next(n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.dump(n.test))
    body = main.body
    i = next(k for k, n in enumerate(body) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "whole_dataset_dicts" for t in n.targets))
    j = i + 1
    while j < len(body) and isinstance(body[j], ast.If) and "task_name" in ast.dump(body[j].test):
        j += 1
    assert j - i == 5, f"expected the four task blocks after whole_dataset_dicts = [], got {j - i - 1}"
    return ast.Module(body=body[i:j], type_ignores=[])


class Patched(ast.NodeTransformer):
    """The loading code with each path literal replaced by the patch's expression."""

    def visit_Constant(self, node):
        if node.value in TASKS:
            return ast.copy_location(ast.parse(patched_expression(TASKS[node.value]), mode="eval").body, node)
        return node


def run(module, task_name):
    ns = {"os": os, "pickle": pickle, "task_name": task_name}
    exec(compile(ast.fix_missing_locations(module), "<loading code>", "exec"), ns)  # noqa: S102
    return ns["whole_dataset_dicts"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_upstream_loading_code_reads_the_same_files_both_ways(script, home, opened):
    src = upstream_src()
    tree = ast.parse((src / script).read_text())
    literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and n.value.startswith("/data/")}
    assert literals == set(TASKS), f"{script}: machine paths {sorted(literals)}, the map has {sorted(TASKS)}"
    code = loading_code(tree)
    patched = Patched().visit(ast.parse(ast.unparse(code)))  # a copy: `code` stays as written
    real_open = builtins.open
    for task_name in ("task1_task2_task3", "task1_task2_taskNRv2"):
        opened.clear()
        as_patched = run(patched, task_name)
        files_patched = list(opened)
        opened.clear()
        shim.map_pickle_paths()  # wraps the recording open, as it wraps the real one in a run
        try:
            as_shim = run(code, task_name)
        finally:
            builtins.open = real_open  # the recording open; the fixture restores the real one
        assert files_patched == list(opened) and len(files_patched) == 3, (task_name, files_patched, opened)
        assert as_patched == as_shim and len(as_shim) == 3


@pytest.mark.skipif(not PATCH.is_file(), reason="the patch is no longer in the tree")
@pytest.mark.parametrize("script", SCRIPTS)
def test_the_patch_made_exactly_these_replacements(script, tmp_path):
    src = upstream_src()
    work = tmp_path / "work"
    work.mkdir()
    for s in SCRIPTS:
        (work / s).write_bytes((src / s).read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=work, check=True)
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(PATCH)], cwd=work, check=True)
    by_patch = loading_code(ast.parse((work / script).read_text()))
    by_test = Patched().visit(loading_code(ast.parse((src / script).read_text())))
    assert ast.dump(by_patch) == ast.dump(by_test)
