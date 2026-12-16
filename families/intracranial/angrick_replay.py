"""E10.2 (Angrick et al. 2024): train the authors' models, replay an online session through their own decoder, score it.

Everything here drives the authors' scripts as they are (cronelab/delayed-speech-synthesis@643d7d4, the patched copy
setup.sh env E10.2 builds); the bench's own code is the seeding, the replay's process handling and the score.

- train(): train_unidirectional_vad.py and train_bidirectional_model.py with the days and epochs of `replicate.sh`
  stages 3 and 4 (test day 2022_11_03, validation day 2022_11_04; 8 and 20 epochs), through angrick_seeded.py, which
  seeds Python, numpy and torch first: upstream sets no seed.
- normalization(): baseline_offline.py (stage 5) on the session day's SyllableRepetition recording.
- replay(): stages 7 and 8 offline. decode_online.py runs with a config of ours (the template config/debug_settings.ini
  with paths, port and the day's statistics filled in); development_amplifier.py then streams the session's .mat to it
  in real time, as the README describes for debugging. The decoder's audio goes to /dev/null instead of SoX; it writes
  log.raw.f64, log.vad.lab and reco/reco_NNNNN.wav as in the closed-loop sessions.
- score(): the bench's implementation of the paper's metric, whose code is not public: "Original and reconstructed
  speech spectrograms were compared using Pearson's correlation coefficients for 80 mel-scaled spectral bins", averaged
  over the bins of each sample (Methods). The original sample is the session's microphone recording over the decoder's
  speech segment (log.vad.lab, as eval/figure_2ab.py cuts it), the reconstructed one is the decoder's wav for that
  segment. Spectrograms as eval/figure_2ab.py computes them (scipy.signal.spectrogram, magnitude, Hann, 800-sample
  windows, 640 overlap: 50 ms windows, 10 ms shift), on the mel scale of the authors' own MelFilterBank
  (local/common.py) with 80 bands, log-compressed (toLogMels). The decoder's stream is placed on the recording by
  matching its raw log (log.raw.f64) to the .mat's samples, so a late start or a dropped packet is seen, not assumed.
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEST_DAY, VAL_DAY = "2022_11_03", "2022_11_04"      # `replicate.sh` stages 3 and 4
VAD_EPOCHS, DEC_EPOCHS = 8, 20
ONLINE_DAYS = ("2023_04_14", "2023_04_18", "2023_04_21")
N_MELS = 80
AUDIO_FS = 16000


def upstream_dir() -> Path:
    root = Path(os.environ["SYNAPTEXT_ROOT"])
    return root / "upstream" / "_patched" / "cronelab__delayed-speech-synthesis"


def data_dir() -> Path:
    return Path(os.environ["SYNAPTEXT_DATA"]) / "angrick2024"


def _run(cmd, cwd, log: Path, env=None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        tail = log.read_text(errors="replace").splitlines()[-30:]
        raise RuntimeError(f"{' '.join(map(str, cmd))} exited {r.returncode}; last lines of {log}:\n" + "\n".join(tail))


def train(out: Path, seed: int, corpus: Path) -> dict:
    """Both models of one seed; returns the paths of their best weights (StoreBestModel's best_model.pth)."""
    up = upstream_dir()
    py = sys.executable
    t0 = time.time()
    vad = out / "nVAD"
    dec = out / "decoding_model"
    for script, dst, epochs in (("train_unidirectional_vad.py", vad, VAD_EPOCHS),
                                ("train_bidirectional_model.py", dec, DEC_EPOCHS)):
        _run([py, str(HERE / "angrick_seeded.py"), "--seed", str(seed), str(up / script), str(corpus), str(dst),
              "--test_day", TEST_DAY, "--val_day", VAL_DAY, "--epochs", str(epochs)],
             cwd=up, log=out / f"{script}.log")
        if not (dst / "best_model.pth").is_file():
            raise RuntimeError(f"{script} wrote no {dst / 'best_model.pth'}")
    return {"vad": str(vad / "best_model.pth"), "decoder": str(dec / "best_model.pth"), "train_s": round(time.time() - t0)}


def session_files(day: str) -> dict:
    d = data_dir() / "download"
    sess = d / "KeywordReading" / "online_sessions" / day
    mats = sorted(sess.glob("KeywordSynthesis_Overt_R*.mat"))
    norms = sorted((d / "SyllableRepetition" / day).glob("*.mat"))
    if len(mats) != 1 or len(norms) != 1:
        raise RuntimeError(f"{day}: expected one session .mat and one SyllableRepetition .mat, found {mats} and {norms}")
    return {"mat": mats[0], "wav": mats[0].with_suffix(".wav"),
            "lab": mats[0].with_name(mats[0].stem + "_trials.lab"), "norm": norms[0]}


def write_config(path: Path, *, norm_base: Path, day: str, norm_mat: Path, out_base: Path, port: int,
                 vad: str, decoder: str, stats: str) -> None:
    """config/debug_settings.ini with its paths filled in; every other value is the template's."""
    c = configparser.ConfigParser()
    c["Normalization"] = {"base_path": str(norm_base), "session": day, "normalization_file": str(norm_mat)}
    c["Decoding"] = {"base_out_dir": str(out_base), "block_size": "256", "address": "127.0.0.1", "port": str(port),
                     "fs": "1000", "package_size": "40", "bad_channels": "[19, 38, 48, 52]",
                     "decoding_model_weights": decoder, "vad_model_weights": vad,
                     "initial_normalization_statistics": stats}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        c.write(fh)


def normalization(out: Path, day: str) -> Path:
    """Stage 5: the day's z-score statistics from its SyllableRepetition recording; returns normalization.npy."""
    f = session_files(day)
    cfg = out / f"norm-{day}.ini"
    write_config(cfg, norm_base=out / "norm", day=day, norm_mat=f["norm"], out_base=out / "decode", port=5556,
                 vad="", decoder="", stats="")
    _run([sys.executable, "baseline_offline.py", str(cfg), "--overwrite"], cwd=upstream_dir(), log=out / f"norm-{day}.log")
    npy = out / "norm" / day / "normalization.npy"
    if not npy.is_file():
        raise RuntimeError(f"baseline_offline.py wrote no {npy}")
    return npy


def replay(out: Path, name: str, mat: Path, *, port: int, vad: str, decoder: str, stats: Path, day: str,
           norm_mat: Path, ready_timeout: float = 300.0, drain_s: float = 20.0, ezmsg_port: int | None = None,
           env: dict | None = None) -> Path:
    """Stages 7 and 8 offline: decode_online.py, then development_amplifier.py streaming mat in real time to it.

    ezmsg_port: the decoder's own ezmsg servers (EZMSG_PORT: the SHM server there, the graph server one above), so
    that decoders running at once never share a graph, whose topics have the same names in each; the decoder's log
    must show its graph server on that port, or the replay stops."""
    up = upstream_dir()
    cfg = out / f"decode-{name}.ini"
    write_config(cfg, norm_base=out / "norm", day=day, norm_mat=norm_mat, out_base=out / "decode", port=port,
                 vad=vad, decoder=decoder, stats=str(stats))
    run_dir = out / "decode" / name
    log = out / f"decode-{name}.log"
    env = dict(os.environ if env is None else env)
    if ezmsg_port is not None:
        env["EZMSG_PORT"] = str(ezmsg_port)
    with open(log, "w") as fh, open(os.devnull, "wb") as null:
        dec = subprocess.Popen([sys.executable, "decode_online.py", str(cfg), "--run", name, "--overwrite"], cwd=up,
                               stdout=null, stderr=fh, start_new_session=True, env=env)
        try:
            # Every unit opens its log file in initialize(), the weights loaded first: wait for the last of them.
            t0 = time.time()
            while not ((run_dir / "log.raw.f64").exists() and (run_dir / "log.lpc.f32").exists()):
                if dec.poll() is not None:
                    raise RuntimeError(f"decode_online.py exited {dec.returncode} before it was ready; see {log}")
                if time.time() - t0 > ready_timeout:
                    raise RuntimeError(f"decode_online.py not ready after {ready_timeout:.0f} s; see {log}")
                time.sleep(1.0)
            time.sleep(5.0)
            if ezmsg_port is not None:
                text = log.read_text(errors="replace")
                if "GraphServer. PID:" not in text or f"@127.0.0.1:{ezmsg_port + 1}" not in text:
                    raise RuntimeError(f"decode_online.py did not start its own graph server on port {ezmsg_port + 1}; "
                                       f"see {log}")
            _run([sys.executable, "development_amplifier.py", str(mat), "--port", str(port)], cwd=up,
                 log=out / f"amplifier-{name}.log", env=env)
            time.sleep(drain_s)   # the last speech segment is decoded and written after the stream ends
        finally:
            if dec.poll() is None:
                os.killpg(dec.pid, signal.SIGINT)   # the README's way to stop it: Ctrl-C
                try:
                    dec.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(dec.pid, signal.SIGKILL)
                    dec.wait()
    return run_dir


# ---- scoring ------------------------------------------------------------------------------------------------------
def load_ecog(mat: Path) -> tuple[np.ndarray, int]:
    """The samples development_amplifier.py streams (signal x gain, float32), as the decoder logs them (float64)."""
    from scipy.io import loadmat
    m = loadmat(str(mat), simplify_cells=True)
    fs = int(m["parameters"]["SamplingRate"]["NumericValue"])
    ecog = (m["signal"] * m["parameters"]["SourceChGain"]["NumericValue"]).astype(np.float32).astype(np.float64)
    return ecog, fs


def align(run_dir: Path, ecog: np.ndarray) -> dict:
    """Where the decoder's stream starts in the recording, and whether it is the recording, contiguous, from there."""
    n_ch = ecog.shape[1]
    raw = np.fromfile(run_dir / "log.raw.f64", dtype=np.float64)
    if raw.size % n_ch:
        raise RuntimeError(f"log.raw.f64 holds {raw.size} values, not a multiple of {n_ch} channels")
    raw = raw.reshape(-1, n_ch)
    hits = np.flatnonzero(np.all(ecog == raw[0], axis=1))
    if hits.size == 0:
        raise RuntimeError("the decoder's first logged sample is nowhere in the recording")
    m = min(200, len(raw))   # a repeated first row: the candidate whose next samples match too
    k = next((int(h) for h in hits if h + m <= len(ecog) and np.array_equal(ecog[h:h + m], raw[:m])), int(hits[0]))
    n = min(len(raw), len(ecog) - k)
    same = np.all(raw[:n] == ecog[k:k + n], axis=1)
    tail = raw[n:]
    return {"offset_samples": k, "logged_samples": int(len(raw)), "matched_samples": int(same.sum()),
            "first_mismatch": None if same.all() else int(np.flatnonzero(~same)[0]),
            "padding_zero": bool(np.all(tail == 0)), "recording_samples": int(len(ecog)),
            "offset_candidates": int(hits.size)}


def read_segments(run_dir: Path) -> list[tuple[float, float]]:
    out = []
    for line in (run_dir / "log.vad.lab").read_text().splitlines():
        if line.strip():
            a, b = line.split("\t")[:2]
            out.append((float(a), float(b)))
    return out


def log_mel(x: np.ndarray, mel) -> np.ndarray:
    """eval/figure_2ab.py's spectrogram, on the authors' MelFilterBank: frames x N_MELS."""
    from scipy.signal import spectrogram
    _, _, sxx = spectrogram(np.asarray(x, dtype=np.float64), AUDIO_FS, mode="magnitude", window="hann",
                            nperseg=800, noverlap=640)
    return mel.toLogMels(sxx.T)


def binwise_r(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Pearson r of each mel bin over time, averaged over the bins where both vary; (mean r, bins used)."""
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(0), b[:n] - b[:n].mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    ok = den > 0
    if n < 2 or not ok.any():
        return float("nan"), 0
    r = (a[:, ok] * b[:, ok]).sum(0) / den[ok]
    return float(r.mean()), int(ok.sum())


def mel_bank():
    sys.path.insert(0, str(upstream_dir()))
    from local.common import MelFilterBank   # the authors' class
    return MelFilterBank(401, N_MELS, AUDIO_FS)


def score(run_dir: Path, mat: Path, wav: Path) -> dict:
    """Per sample: the decoder's wav against the microphone over the same segment."""
    from scipy.io.wavfile import read as wavread
    ecog, fs = load_ecog(mat)
    al = align(run_dir, ecog)
    sr, audio = wavread(str(wav))
    if sr != AUDIO_FS:
        raise RuntimeError(f"{wav}: {sr} Hz, expected {AUDIO_FS}")
    segs = read_segments(run_dir)
    recos = sorted((run_dir / "reco").glob("reco_*.wav"))
    mel = mel_bank()
    t0 = al["offset_samples"] / fs
    samples = []
    for i, ((start, stop), rf) in enumerate(zip(segs, recos)):
        _, reco = wavread(str(rf))
        a, b = int(round((t0 + start) * AUDIO_FS)), int(round((t0 + stop) * AUDIO_FS))
        orig = audio[a:b]
        r, bins = binwise_r(log_mel(orig, mel), log_mel(reco, mel))
        samples.append({"i": i, "start_s": round(t0 + start, 2), "stop_s": round(t0 + stop, 2),
                        "orig_samples": int(len(orig)), "reco_samples": int(len(reco)), "r": r, "bins": bins})
    rs = np.array([s["r"] for s in samples], dtype=float)
    return {"alignment": al, "fs": fs, "audio_s": round(len(audio) / AUDIO_FS, 2),
            "recording_s": round(len(ecog) / fs, 2), "segments": len(segs), "reco_files": len(recos),
            "r_mean": float(np.nanmean(rs)) if rs.size else None, "r_sd": float(np.nanstd(rs)) if rs.size else None,
            "samples": samples}


def _n_stimuli(m: dict) -> int:
    """How many stimuli a recording lists, as ExperimentMapping.extract_stimuli_values reads them."""
    v = np.asarray(m["parameters"]["Stimuli"]["Value"], dtype=object)
    return 1 if v.ndim == 1 else len(v[0])


def mirror(src: Path, dst: Path, days: list[str]) -> int:
    """The offline recordings prepare_corpus.py reads, as links under dst, but for any .mat whose `states` is a bare
    array: there, a copy with states = {"StimulusCode": that array}.

    In the OSF files of 2022_10_27 (KeywordReading_Overt_R01.mat and SyllableRepetition_Overt.mat; job
    good_potato_3jcpzkb0d0) `states` is one uint16 vector, not the struct with a StimulusCode field that every other
    recording has and BCI2000MatFile.trial_indices() indexes. It is read as StimulusCode only if it is as long as the
    signal and holds only codes 0..n (n the recording's own number of stimuli) with at least one stimulus; otherwise
    nothing is converted and this fails."""
    from scipy.io import loadmat, savemat
    if dst.exists():
        import shutil
        shutil.rmtree(dst)
    n_conv = 0
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        if not any(p in days for p in rel.parts) or "online_sessions" in rel.parts:
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix == ".mat":
            m = loadmat(str(f), simplify_cells=True)
            st = m["states"]
            if not isinstance(st, dict):
                st = np.asarray(st)
                n_sig, n_stim = len(m["signal"]), _n_stimuli(m)
                vals = np.unique(st)
                ok = (st.ndim == 1 and len(st) == n_sig and np.issubdtype(st.dtype, np.integer)
                      and vals.min() >= 0 and vals.max() <= n_stim and len(vals) >= 2)
                print(f"[angrick-states] {rel}: bare {st.dtype} vector of {len(st)} (signal {n_sig}), values "
                      f"{vals.tolist()[:12]}, {n_stim} stimuli: {'read as StimulusCode' if ok else 'refused'}", flush=True)
                if not ok:
                    raise SystemExit(f"{rel}: its states vector is not a StimulusCode for this recording")
                m = {k: v for k, v in m.items() if not k.startswith("__")}
                m["states"] = {"StimulusCode": st}
                savemat(str(out), m, do_compression=False)
                n_conv += 1
                continue
        if f.suffix == ".wav":
            n_conv += _wav_int16(f, out, rel)
            continue
        out.symlink_to(f)
    print(f"[angrick-states] {n_conv} file(s) converted; the rest linked under {dst}", flush=True)
    return 0


def _wav_int16(f: Path, out: Path, rel: Path) -> int:
    """The recording's audio as 16-bit PCM, which the authors' LPC encoder takes (LPCNet.pyx compute_LPC_features:
    int16 only). The OSF wavs hold 4 bytes per sample (64 kB per second at 16 kHz; job gray_forest_07pp0sjcjp stopped
    there). Standard conversions only, one line each in the log: int16 is linked as it is; int32 whose values fit in
    16 bits is cast without loss; other int32 keeps its 16 most significant bits; float in [-1, 1] is scaled by 32767."""
    from scipy.io.wavfile import read as wavread, write as wavwrite
    sr, x = wavread(str(f))
    if x.dtype == np.int16:
        out.symlink_to(f)
        return 0
    peak = float(np.max(np.abs(x.astype(np.float64)))) if x.size else 0.0
    if x.dtype == np.int32 and peak <= 32767:
        y, how = x.astype(np.int16), "int32 within 16 bits, cast"
    elif x.dtype == np.int32:
        y, how = (x >> 16).astype(np.int16), "int32, top 16 bits"
    elif np.issubdtype(x.dtype, np.floating) and peak <= 1.0:
        y, how = np.round(x * 32767).astype(np.int16), "float in [-1, 1], scaled by 32767"
    else:
        raise SystemExit(f"{rel}: {x.dtype} audio with peak {peak:g}: no standard conversion to int16")
    print(f"[angrick-wav] {rel}: {sr} Hz {x.dtype}, peak {peak:g}: {how}", flush=True)
    wavwrite(str(out), sr, y)
    return 1


def inspect() -> int:
    """`inspect`: how each recording's states load (the structure BCI2000MatFile.trial_indices() indexes)."""
    from scipy.io import loadmat
    root = data_dir() / "download"
    for f in sorted(root.rglob("*.mat")):
        try:
            m = loadmat(str(f), simplify_cells=True)
            st = m.get("states")
            if isinstance(st, dict):
                desc = f"dict, StimulusCode {np.shape(st.get('StimulusCode'))}"
            else:
                desc = f"{type(st).__name__} shape {np.shape(st)} dtype {getattr(st, 'dtype', None)}"
                if isinstance(st, np.ndarray) and st.size and isinstance(st.flat[0], dict):
                    desc += f", element keys {sorted(st.flat[0])[:6]}"
            print(f"[angrick-mat] {f.relative_to(root)}: keys {sorted(k for k in m if not k.startswith('__'))}; states {desc}",
                  flush=True)
        except Exception as e:   # one line per file, whatever goes wrong
            print(f"[angrick-mat] {f.relative_to(root)}: {type(e).__name__}: {e}", flush=True)
    return 0


def main(argv=None) -> int:
    """`check`: one seed, one online day, end to end; prints one JSON line (job log), writes nothing to results/.
    `inspect`: one line per recording, how it loads."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["check", "inspect", "mirror"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--src", type=Path, help="mirror: the download folder")
    ap.add_argument("--days", default="", help="mirror: comma-separated days to include")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--day", default="2023_04_18")
    ap.add_argument("--port", type=int, default=5601)
    a = ap.parse_args(argv)
    if a.cmd == "inspect":
        return inspect()
    if a.cmd == "mirror":
        if a.src is None or a.out is None or not a.days:
            ap.error("mirror needs --src, --out and --days")
        return mirror(a.src, a.out, a.days.split(","))
    if a.out is None:
        ap.error("check needs --out")
    corpus = data_dir() / "work" / "corpus"
    a.out.mkdir(parents=True, exist_ok=True)
    w = train(a.out / f"seed{a.seed}", a.seed, corpus)
    stats = normalization(a.out, a.day)
    f = session_files(a.day)
    t0 = time.time()
    run_dir = replay(a.out, f"seed{a.seed}-{a.day}", f["mat"], port=a.port, vad=w["vad"], decoder=w["decoder"],
                     stats=stats, day=a.day, norm_mat=f["norm"])
    s = score(run_dir, f["mat"], f["wav"])
    s["replay_s"] = round(time.time() - t0)
    s["train_s"] = w["train_s"]
    s["trials_lab_head"] = f["lab"].read_text(errors="replace").splitlines()[:5] if f["lab"].is_file() else None
    rs = [x["r"] for x in s["samples"]]
    s["samples"] = s["samples"][:5]
    s["r_quartiles"] = [float(q) for q in np.nanpercentile(rs, [25, 50, 75])] if rs else None
    print("[angrick-check] " + json.dumps(s), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
