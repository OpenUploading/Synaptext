#!/usr/bin/env python
"""Check that the official GLIM checkpoint loads on CPU in envs/reading_eeg_glim (E2.1 prerequisite).

1. sha256 of the file against the value recorded when it was downloaded from figshare;
2. GLIM(**hyper_parameters).load_state_dict(state_dict, strict=True): every saved tensor has a home and
   no GLIM parameter is left uninitialised (the frozen flan-t5 text model is not in the checkpoint by
   design, see GLIM.on_save_checkpoint, and is only built in setup());
3. GLIM.load_from_checkpoint(..., map_location='cpu', strict=False), exactly as upstream test.py does;
4. with --generate: setup() builds google/flan-t5-large (bf16, HF cache) and GLIM.predict(..., generate=True)
   runs on two random-noise EEG inputs. This only proves the forward path runs; the text is meaningless.

Usage: source families/reading_eeg/re_env.sh glim
             CUDA_VISIBLE_DEVICES= python families/reading_eeg/check_glim_ckpt.py --generate
"""
import argparse
import hashlib
import os
import sys

EXPECTED_SHA256 = "25fcd31d1d6cafc9a0656c50a4916ba6ee106884b269d347284784cc0522c8ba"  # figshare 29115161 v1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("RE_GLIM_CKPT"))
    ap.add_argument("--glim-src", default=os.environ.get("RE_GLIM_SRC"))
    ap.add_argument("--generate", action="store_true")
    a = ap.parse_args()

    h = hashlib.sha256()
    with open(a.ckpt, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print("sha256", h.hexdigest(), "OK" if h.hexdigest() == EXPECTED_SHA256 else "MISMATCH")
    assert h.hexdigest() == EXPECTED_SHA256

    sys.path.insert(0, a.glim_src)
    import torch
    import lightning
    from model.glim import GLIM

    print("torch", torch.__version__, "lightning", lightning.__version__, "cuda visible:", torch.cuda.is_available())
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    print("checkpoint keys:", sorted(ck.keys()))
    print("epoch", ck.get("epoch"), "global_step", ck.get("global_step"),
          "lightning", ck.get("pytorch-lightning_version"))
    hp = dict(ck["hyper_parameters"])
    print("hyper_parameters:", {k: hp[k] for k in sorted(hp)})
    sd = ck["state_dict"]
    n = sum(v.numel() for v in sd.values())
    print(f"state_dict: {len(sd)} tensors, {n/1e6:.2f} M values, text_model keys: {sum('text_model' in k for k in sd)}")

    m = GLIM(**hp)
    res = m.load_state_dict(sd, strict=True)
    print("strict load_state_dict:", res)

    m2 = GLIM.load_from_checkpoint(a.ckpt, map_location="cpu", strict=False)
    same = all(torch.equal(p, m.state_dict()[k]) for k, p in m2.state_dict().items())
    print("load_from_checkpoint (as test.py): OK, tensors identical to strict load:", same)

    if a.generate:
        m2.eval()
        m2.setup("test")  # AutoTokenizer + T5ForConditionalGeneration(text_model_id, bf16) from the HF cache
        g = torch.Generator().manual_seed(0)
        eeg = torch.randn(2, hp.get("input_eeg_len", 1280), hp.get("input_dim", 128), generator=g)
        mask = torch.ones(2, hp.get("input_eeg_len", 1280), dtype=torch.int8)
        prompts = [("<NR>", "<TSR>"), ("ZuCo1", "ZuCo1"), ("ZAB", "ZDM")]
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            probs, texts = m2.predict(eeg, mask, prompts, generate=True)
        print("predict(generate=True) on noise EEG:", texts, "probs shape", tuple(probs.shape))
    print("GLIM checkpoint check OK")


if __name__ == "__main__":
    main()
