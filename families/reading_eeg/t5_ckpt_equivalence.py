"""Gradient checkpointing on NeuSpeech's T5Translator is numerically equivalent.

E2.4's T5 cells and E2.5's T5 arm train with upstream_shim.py train --grad-ckpt t5, so that t5-large at batch 32 fits
a 24 GiB cap. This script checks that the --grad-ckpt t5 path computes what upstream computes. It runs in the wang env
(torch 1.9, transformers 4.34.1, t5-large from the bench HF cache), on CPU, with the upstream model class
(model_decoding.T5Translator from the pinned NeuSpeech source) and one tiny fixed batch built the way upstream's
data.py and train_model() build theirs: 840 EEG features per word, zero-padded words, float masks
(input_attn_mask 1 = word, input_attn_mask_invert 1 = padding), T5 targets padded to max_length with pads set to -100.

  A  upstream as is (T5ForConditionalGeneration.from_pretrained, no checkpointing);
  B  the model built after upstream_shim.enable_t5_grad_checkpointing() (the --grad-ckpt t5 path), loaded with A's
     initial weights.

Both run model.train() (dropout on) from the same seed. Pass criteria (replacing an
elementwise atol of 1e-8, which is below float32 rounding):
  1. the loss is equal within 1e-6 relative;
  2. per parameter tensor, max|gA - gB| <= 1e-5 * max|gA|;
  3. float64 reference (dropout 0, since float64 dropout would draw other masks): A and B are each compared with
     the same computation in float64; the worst A-vs-B difference is at most 0.1 x the worst A-vs-float64 difference,
     and per tensor B's error over A's error has p95 <= 1.5. This is what shows "equivalent", not only "close":
     checkpointing changes the gradients by much less than float32 itself does, and B is as accurate as A;
  4. the parameters after one upstream optimizer step (SGD, lr 2e-5, momentum 0.9) are allclose (rtol 1e-5,
     atol 1e-8);
  5. B really checkpoints: transformers' checkpoint() is called once per T5 block (24 encoder + 24 decoder); every
     parameter group has gradients; none is all-zero; the only None gradients are the parameters upstream never
     uses, None in both runs (T5Translator registers additional_encoder_layer, but nn.TransformerEncoder deep-copies
     it into additional_encoder).
Why A and B differ at all: the encoder output feeds all 24 decoder cross-attentions and block 0's position bias is
reused by every encoder block; with checkpointing those 24 gradient contributions are summed in another order.

Prints one JSON object (max |difference| per check and per parameter group). Exit status 0 only if every check holds.
  python t5_ckpt_equivalence.py [--src <NeuSpeech source>] [--out result.json]
tests/test_reading_eeg_e2.py runs it in the wang env.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
UNUSED_PREFIXES = ("additional_encoder_layer.",)  # registered by T5Translator, never called (deep-copied)
RTOL, ATOL = 1e-5, 1e-8          # criterion 4 (parameters after one step)
LOSS_RTOL = 1e-6                  # criterion 1
TENSOR_RTOL = 1e-5                # criterion 2
F64_FRACTION, F64_P95 = 0.1, 1.5  # criterion 3
SEED_INIT, SEED_STEP = 0, 312
WORDS = 10      # word slots per sample (upstream max_len is 56; short sequences keep the CPU run small)
TARGET_LEN = 12


def default_src():
    root = os.environ.get("SYNAPTEXT_ROOT") or os.path.join(os.path.expanduser("~"), ".synaptext")
    return os.path.join(root, "upstream", "NeuSpeech__EEG-To-Text")  # the clone E2.4/E2.5 train from


def fixed_batch(tok):
    """Two samples shaped like upstream's: 7 and 10 real words; float masks; targets with pads -> -100."""
    import torch
    g = torch.Generator().manual_seed(1234)
    x = torch.zeros(2, WORDS, 105 * 8)
    masks = torch.zeros(2, WORDS)        # input_attn_mask: 1 is not masked
    invert = torch.ones(2, WORDS)        # input_attn_mask_invert: 1 is masked out
    for i, n in enumerate((7, WORDS)):
        x[i, :n] = torch.randn(n, 105 * 8, generator=g)
        masks[i, :n] = 1
        invert[i, :n] = 0
    t = tok(["He was born in Germany.", "The film was released in 1999 by a small studio."],
            padding="max_length", max_length=TARGET_LEN, truncation=True, return_tensors="pt").input_ids
    t[t == tok.pad_token_id] = -100      # train_model(): replace padding ids in target_ids with -100
    return x.float(), masks, invert, t


def build_model(T5Translator, T5):
    pretrained = T5.from_pretrained("t5-large")
    return T5Translator(pretrained, in_feature=105 * 8, decoder_embedding_size=1024, additional_encoder_nhead=8,
                        additional_encoder_dim_feedforward=2048)


def step(model, batch):
    """One upstream training step: zero_grad, forward in train mode, loss.backward(), SGD momentum step."""
    import torch
    opt = torch.optim.SGD(model.parameters(), lr=2e-5, momentum=0.9)   # train_decoding.py step 2 optimizer
    model.train()
    opt.zero_grad()
    torch.manual_seed(SEED_STEP)
    loss = model(*batch).loss
    loss.backward()
    grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in model.named_parameters()}
    opt.step()
    after = {n: p.detach().clone() for n, p in model.named_parameters()}
    return float(loss.detach()), grads, after


def group(name):
    if name.startswith("pretrained.encoder."):
        return "t5_encoder"
    if name.startswith("pretrained.decoder."):
        return "t5_decoder"
    if name.startswith(("pretrained.shared", "pretrained.lm_head")):
        return "t5_shared_embedding"
    if name.startswith(("additional_encoder.", "fc1.")):
        return "eeg_projection"
    if name.startswith(UNUSED_PREFIXES):
        return "unused_by_upstream"
    return "other"


def run(src):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    sys.path.insert(0, src)
    sys.path.insert(0, HERE)
    from transformers import T5ForConditionalGeneration as T5, T5Tokenizer
    import transformers.models.t5.modeling_t5 as mt5
    from model_decoding import T5Translator
    import upstream_shim

    upstream_shim.load_bin_weights()   # as in every shim run: pytorch_model.bin, never a cached safetensors
    tok = T5Tokenizer.from_pretrained("t5-large")
    batch = fixed_batch(tok)

    torch.manual_seed(SEED_INIT)
    a = build_model(T5Translator, T5)
    init = {k: v.detach().clone() for k, v in a.state_dict().items()}
    a_ckpt = a.pretrained.encoder.gradient_checkpointing or a.pretrained.decoder.gradient_checkpointing
    loss_a, grads_a, after_a = step(a, batch)
    del a

    upstream_shim.enable_t5_grad_checkpointing()
    calls = {"n": 0}
    orig_checkpoint = mt5.checkpoint

    def counting_checkpoint(*args, **kw):
        calls["n"] += 1
        return orig_checkpoint(*args, **kw)

    mt5.checkpoint = counting_checkpoint
    torch.manual_seed(SEED_INIT)
    b = build_model(T5Translator, T5)
    b.load_state_dict(init)
    b_ckpt = b.pretrained.encoder.gradient_checkpointing and b.pretrained.decoder.gradient_checkpointing
    loss_b, grads_b, after_b = step(b, batch)
    mt5.checkpoint = orig_checkpoint
    n_blocks = len(b.pretrained.encoder.block) + len(b.pretrained.decoder.block)

    res = {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
           "model": "NeuSpeech T5Translator(t5-large), upstream model_decoding.py", "batch": "2 samples, "
           f"{WORDS} word slots x 840 features, targets padded to {TARGET_LEN}", "tolerance": {"rtol": RTOL, "atol": ATOL},
           "checkpointing_off_in_A": not a_ckpt, "checkpointing_on_in_B": bool(b_ckpt),
           "checkpoint_calls_in_B": calls["n"], "t5_blocks": n_blocks,
           "loss_A": loss_a, "loss_B": loss_b, "loss_abs_diff": abs(loss_a - loss_b)}
    groups, none_both, none_one, zero, bad = {}, [], [], [], []
    for n in grads_a:
        ga, gb = grads_a[n], grads_b[n]
        if ga is None and gb is None:
            none_both.append(n)
            continue
        if ga is None or gb is None:
            none_one.append(n)
            continue
        d = float((ga - gb).abs().max())
        scale = float(ga.abs().max())
        rel = d / scale if scale else 0.0
        gname = group(n)
        g = groups.setdefault(gname, {"n_params": 0, "grad_max_abs_diff": 0.0, "grad_max_abs": 0.0,
                                      "max_tensor_rel_diff": 0.0, "worst_tensor": None})
        g["n_params"] += 1
        g["grad_max_abs_diff"] = max(g["grad_max_abs_diff"], d)
        g["grad_max_abs"] = max(g["grad_max_abs"], scale)
        if rel >= g["max_tensor_rel_diff"]:
            g["max_tensor_rel_diff"], g["worst_tensor"] = rel, n
        if not torch.allclose(ga, gb, rtol=RTOL, atol=ATOL):
            bad.append(n)                    # informational only: elementwise, below float32 rounding
        if float(ga.abs().max()) == 0.0:
            zero.append(n)
    after_diff = max(float((after_a[n] - after_b[n]).abs().max()) for n in after_a)
    after_bad = [n for n in after_a if not torch.allclose(after_a[n], after_b[n], rtol=RTOL, atol=ATOL)]
    expected_none = sorted(n for n in grads_a if n.startswith(UNUSED_PREFIXES))
    worst_rel = max(g["max_tensor_rel_diff"] for g in groups.values())
    res.update({"grad_groups": groups, "grad_max_abs_diff": max(g["grad_max_abs_diff"] for g in groups.values()),
                "grad_worst_tensor_rel_diff": worst_rel,
                "grads_elementwise_not_allclose_info": len(bad), "grads_all_zero": zero,
                "grads_none_in_both": len(none_both), "grads_none_in_one_run_only": none_one,
                "grads_none_are_exactly_the_unused_params": sorted(none_both) == expected_none,
                "params_after_step_max_abs_diff": after_diff, "params_after_step_not_allclose": after_bad})
    f64 = float64_reference(T5Translator, T5, batch, init, orig_checkpoint, mt5)
    res["float64_reference"] = f64
    ab, af = f64["max_tensor_rel_diff"]["A_vs_B"]["value"], f64["max_tensor_rel_diff"]["A_vs_float64"]["value"]
    checks = {
        "1_loss_equal": abs(loss_a - loss_b) <= LOSS_RTOL * abs(loss_a),
        "2_grads_within_1e-5_of_each_tensor_max": worst_rel <= TENSOR_RTOL,
        "3a_float64_A_vs_B_at_most_0.1_of_A_vs_float64": ab <= F64_FRACTION * af,
        "3b_float64_B_over_A_error_p95_at_most_1.5": f64["B_err_over_A_err_vs_float64"]["p95"] <= F64_P95,
        "4_params_after_one_sgd_step_allclose": not after_bad,
        "5a_B_checkpoints_every_T5_block": bool(b_ckpt) and not a_ckpt and calls["n"] == n_blocks,
        "5b_every_group_has_grads": all(k in groups for k in ("t5_encoder", "t5_decoder", "t5_shared_embedding",
                                                              "eeg_projection")),
        "5c_no_all_zero_grad": not zero,
        "5d_none_grads_only_the_unused_params": not none_one and sorted(none_both) == expected_none,
    }
    res["summary"] = {   # the five numbers quoted in records and the PR
        "loss_abs_diff": abs(loss_a - loss_b),
        "grad_worst_tensor_rel_diff": worst_rel,
        "float64_A_vs_B": ab, "float64_A_vs_float64": af,
        "float64_B_over_A_error_p95": f64["B_err_over_A_err_vs_float64"]["p95"],
        "params_after_step_max_abs_diff": after_diff,
    }
    res["checks"] = checks
    res["ok"] = all(checks.values())
    return res


def no_dropout(model):
    """Dropout probability 0 everywhere (nn.Dropout modules and the float `dropout` of attention modules)."""
    import torch
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
        if isinstance(getattr(mod, "dropout", None), float):
            mod.dropout = 0.0
    return model


def float64_reference(T5Translator, T5, batch, init, orig_checkpoint, mt5):
    """Diagnostic: how far upstream (A, float32) and the checkpointed model (B, float32) each are from the same
    computation in float64, with dropout at 0 (float64 dropout would draw different masks). If B is as close to the
    float64 gradients as A is, the A-B differences are float32 rounding (summation order), not a different result."""
    import torch

    def grads(dtype, ckpt):
        mt5.checkpoint = orig_checkpoint
        torch.manual_seed(SEED_INIT)
        m = build_model(T5Translator, T5)          # from_pretrained is patched: undo checkpointing for A and C
        if not ckpt:
            m.pretrained.gradient_checkpointing_disable()
        m.load_state_dict(init)
        m = no_dropout(m.to(dtype))
        x, masks, invert, t = batch
        b = (x.to(dtype), masks.to(dtype), invert.to(dtype), t)
        m.train()
        m.zero_grad()
        torch.manual_seed(SEED_STEP)
        loss = m(*b).loss
        loss.backward()
        out = {n: p.grad.detach().double().clone() for n, p in m.named_parameters() if p.grad is not None}
        return float(loss.detach()), out

    loss_a, ga = grads(torch.float32, False)
    loss_b, gb = grads(torch.float32, True)
    loss_c, gc = grads(torch.float64, False)
    worst = {"A_vs_B": (0.0, None), "A_vs_float64": (0.0, None), "B_vs_float64": (0.0, None)}
    ratios = []
    for n, ref in gc.items():
        scale = float(ref.abs().max()) or 1.0
        for key, x, y in (("A_vs_B", ga[n], gb[n]), ("A_vs_float64", ga[n], ref), ("B_vs_float64", gb[n], ref)):
            r = float((x - y).abs().max()) / scale
            if r >= worst[key][0]:
                worst[key] = (r, n)
        ea = float((ga[n] - ref).abs().max())
        eb = float((gb[n] - ref).abs().max())
        ratios.append(eb / ea if ea else (1.0 if eb == 0 else float("inf")))
    ratios.sort()
    return {"dropout": 0.0, "loss_A": loss_a, "loss_B": loss_b, "loss_float64": loss_c,
            "max_tensor_rel_diff": {k: {"value": v[0], "tensor": v[1]} for k, v in worst.items()},
            "B_err_over_A_err_vs_float64": {"median": ratios[len(ratios) // 2], "p95": ratios[int(0.95 * len(ratios))],
                                            "max": ratios[-1], "n_tensors": len(ratios)}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=default_src())
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = run(args.src)
    text = json.dumps(res, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    print(text)
    print("t5 grad-ckpt equivalence: " + ("ok" if res["ok"] else "FAILED"))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
