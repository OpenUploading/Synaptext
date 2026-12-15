#!/usr/bin/env python
"""Can an env run the HEAD model wrappers of Wang (BrainTranslator) and NeuSpeech (T5Translator)?

For each wrapper: forward() = the teacher-forced path (-tf True), generate() = the autoregressive path
(-tf False / NeuSpeech's model.generate). Also checks that generate() ignores the target ids the eval
scripts pass to it as `labels`, i.e. the autoregressive numbers are not silently teacher-forced.
Uses tiny random BART/T5 models with d_model=1024 (the wrappers' fc1 width), so no weights are downloaded;
NeuSpeech's T5Translator does fetch the t5-large tokenizer.

This is why envs/reading_eeg_wang has transformers 4.34.1 instead of the upstream 4.6.1:
  4.6.1 : forward OK, generate FAIL (TypeError: BartEncoder/T5Stack got multiple values for 'return_dict')
  4.34.1: forward OK, generate OK, generate output independent of labels

Usage: source families/reading_eeg/re_env.sh wang
             CUDA_VISIBLE_DEVICES= python families/reading_eeg/check_generate_api.py $RE_WANG_SRC $RE_NEUSPEECH_SRC
"""
import sys

import torch
import transformers
from transformers import BartConfig, BartForConditionalGeneration, T5Config, T5ForConditionalGeneration


def main(wang, neu):
    print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)
    torch.manual_seed(0)
    B, L = 2, 56
    x = torch.randn(B, L, 840)
    m = torch.zeros(B, L)
    m[:, :10] = 1
    mi = 1 - m
    t1 = torch.randint(5, 1000, (B, L))
    t1[:, 20:] = -100
    t2 = torch.randint(5, 1000, (B, L))
    t2[:, 30:] = -100
    ok = True

    def run(name, model, gen_kw):
        nonlocal ok
        try:
            print(f"  {name} forward (teacher forcing): OK loss={model(x, m, mi, t1).loss.item():.3f}", flush=True)
        except Exception as e:
            ok = False
            print(f"  {name} forward (teacher forcing): FAIL {type(e).__name__}: {str(e).splitlines()[0][:300]}")
        try:
            a = model.generate(x, m, mi, t1, **gen_kw)
            b = model.generate(x, m, mi, t2, **gen_kw)
            print(f"  {name} generate: OK shape={tuple(a.shape)}; same output for two different label tensors: "
                  f"{torch.equal(a, b)}", flush=True)
            ok = ok and torch.equal(a, b)
        except Exception as e:
            ok = False
            print(f"  {name} generate: FAIL {type(e).__name__}: {str(e).splitlines()[0][:300]}")

    sys.path.insert(0, wang)
    import model_decoding as W
    bart = BartForConditionalGeneration(BartConfig(
        d_model=1024, encoder_layers=1, decoder_layers=1, encoder_attention_heads=16, decoder_attention_heads=16,
        encoder_ffn_dim=64, decoder_ffn_dim=64))
    run("Wang BrainTranslator", W.BrainTranslator(bart).eval(),
        dict(max_length=20, num_beams=5, do_sample=False, repetition_penalty=5.0))  # as Wang eval_decoding.py

    del sys.modules["model_decoding"]
    sys.path[0] = neu
    import model_decoding as N
    t5 = T5ForConditionalGeneration(T5Config(
        d_model=1024, d_ff=64, num_layers=1, num_decoder_layers=1, num_heads=16, d_kv=64,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))
    # NeuSpeech eval uses do_sample=True (beam sampling); greedy beams here so the labels check is exact
    run("NeuSpeech T5Translator", N.T5Translator(t5).eval(),
        dict(max_length=20, num_beams=5, do_sample=False, repetition_penalty=5.0, no_repeat_ngram_size=2))
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
