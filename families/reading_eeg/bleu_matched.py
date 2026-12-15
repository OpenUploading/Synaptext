"""NeuSpeech's BLEU applied to Wang-eval outputs (E2.2, E2.5): the exact upstream call on BART subword tokens.

Why: E2.2's targets (Jo et al. v4 Table 2, BART EEG/EEG) were scored by NeuSpeech's eval, not by Wang's. A
2-point criterion against them means something only if E2.2 is scored the same way.

NeuSpeech/EEG-To-Text eval_decoding.py (upstream.lock) scores, per test sample (batch 1, BartTokenizer
facebook/bart-large):
    target_tokens = tokenizer.convert_ids_to_tokens(target_ids, skip_special_tokens=True)
    tf:  argmax ids over all positions, cut at the first </s>, convert_ids_to_tokens(..., skip_special_tokens=True)
    ar:  tokenizer.batch_decode(generated, skip_special_tokens=True)[0] -> tokenizer.encode -> cut at the first
         </s> -> convert_ids_to_tokens(..., skip_special_tokens=True)
and then corpus_bleu([[target_tokens], ...], [pred_tokens, ...], weights=w) for the four weights in WEIGHTS.

Wang's eval writes strings only ("Predicted: ..." / "True: ..."). Its TF string decodes the argmax over all
positions, without NeuSpeech's cut at </s>. So upstream_shim.py records the ids that Wang's eval passes to
tokenizer.batch_decode (env SYNAPTEXT_DECODE_IDS_OUT, one JSON line per sample: kind target|prediction, ids). With
that file, every token list is built from the ids exactly as above: AR re-encodes the string decoded from the
generated ids, as NeuSpeech does. Without it (an eval run before the capture existed), the targets and both
modes come from re-encoding the saved strings. That is exact for AR, and for targets up to decode/encode round
trips. It is approximate for TF, because there is no </s> cut. The output names the source of each list.

Runs in the wang env (nltk 3.5, transformers 4.34.1, HF_HOME from env.sh, offline):
  python bleu_matched.py score --txt <...-all_decoding_results.txt> --mode tf|ar [--ids decode_ids_tf.jsonl] --out X.json
  python bleu_matched.py self-test        # known answers; tests/test_reading_eeg_e2.py runs it in the wang env
The parsing helpers import only the standard library, so the core env's tests can import this file.
"""
import argparse
import json
import math
import os
import sys
import tempfile

WEIGHTS = [(1.0,), (0.5, 0.5), (1. / 3., 1. / 3., 1. / 3.), (0.25, 0.25, 0.25, 0.25)]  # upstream weights_list
TOKENIZER = "facebook/bart-large"
IMPL = ("NLTK corpus_bleu on BART subword tokens, NeuSpeech eval_decoding.py's call and token handling "
        "(families/reading_eeg/bleu_matched.py)")


def parse_wang_txt(path):
    """[(predicted, true)] in file order from a Wang eval *-all_decoding_results.txt."""
    pred, true = [], []
    with open(path, errors="replace") as f:
        for line in f.read().splitlines():
            if line.startswith("Predicted: "):
                pred.append(line[len("Predicted: "):])
            elif line.startswith("True: "):
                true.append(line[len("True: "):])
    if len(pred) != len(true):
        raise ValueError(f"{path}: {len(pred)} Predicted lines vs {len(true)} True lines")
    return list(zip(pred, true))


def read_ids(path):
    """{'target': [ids, ...], 'prediction': [ids, ...]} from the shim's JSON lines (other calls ignored)."""
    out = {"target": [], "prediction": []}
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if d["kind"] in out:
                    out[d["kind"]].append(d["ids"])
    return out


def cut_at_eos(ids, eos):
    """NeuSpeech's loop: keep tokens up to, not including, the first </s>."""
    out = []
    for t in ids:
        if t != eos:
            out.append(t)
        else:
            break
    return out


def load_tokenizer():
    from transformers import BartTokenizer
    return BartTokenizer.from_pretrained(TOKENIZER)


def target_tokens(tok, ids):
    return tok.convert_ids_to_tokens(list(ids), skip_special_tokens=True)


def tf_tokens(tok, ids):
    return tok.convert_ids_to_tokens(cut_at_eos(list(ids), tok.eos_token_id), skip_special_tokens=True)


def string_tokens(tok, s):
    """NeuSpeech's AR path from a decoded string: encode, cut at </s>, drop special tokens."""
    return tok.convert_ids_to_tokens(cut_at_eos(tok.encode(s), tok.eos_token_id), skip_special_tokens=True)


def ar_tokens(tok, generated_ids):
    return string_tokens(tok, tok.batch_decode([list(generated_ids)], skip_special_tokens=True)[0])


def corpus_scores(refs, hyps):
    from nltk.translate.bleu_score import corpus_bleu
    refs = [[r] for r in refs]
    return [corpus_bleu(refs, hyps, weights=w) for w in WEIGHTS]


def score(txt, mode, ids_path=None, tok=None):
    tok = tok or load_tokenizer()
    pairs = parse_wang_txt(txt)
    if ids_path and os.path.exists(ids_path):
        ids = read_ids(ids_path)
        if not (len(ids["target"]) == len(ids["prediction"]) == len(pairs)):
            raise ValueError(f"{ids_path}: {len(ids['target'])} target / {len(ids['prediction'])} prediction rows "
                             f"vs {len(pairs)} samples in {txt}")
        refs = [target_tokens(tok, t) for t in ids["target"]]
        hyps = [tf_tokens(tok, p) if mode == "tf" else ar_tokens(tok, p) for p in ids["prediction"]]
        dec = tok.batch_decode
        same = sum(dec([p], skip_special_tokens=True)[0] == pr and dec([t], skip_special_tokens=True)[0] == tr
                   for p, t, (pr, tr) in zip(ids["prediction"], ids["target"], pairs))
        src = {"targets_from": "ids", "predictions_from": "ids", "strings_equal_decoded_ids": same}
    else:
        refs = [string_tokens(tok, tr) for _, tr in pairs]
        hyps = [string_tokens(tok, pr) for pr, _ in pairs]
        src = {"targets_from": "strings", "predictions_from": "strings" + (" (no </s> cut: approximate)"
                                                                            if mode == "tf" else "")}
    b = corpus_scores(refs, hyps)
    return {"bleu1": b[0], "bleu2": b[1], "bleu3": b[2], "bleu4": b[3], "n": len(pairs), "mode": mode,
            "impl": IMPL, **src}


def neuspeech_transcription(tok, target_ids, tf_pred_ids, ar_generated_ids):
    """NeuSpeech eval_decoding.py's per-sample lines, transcribed (the self-test compares score() with this)."""
    t_list, tf_list, ar_list = [], [], []
    for target, pred_prev, gen in zip(target_ids, tf_pred_ids, ar_generated_ids):
        t_list.append([tok.convert_ids_to_tokens(target, skip_special_tokens=True)])
        truncated_prediction_previous = []
        for t in pred_prev:
            if t != tok.eos_token_id:
                truncated_prediction_previous.append(t)
            else:
                break
        tf_list.append(tok.convert_ids_to_tokens(truncated_prediction_previous, skip_special_tokens=True))
        predicted_string = tok.batch_decode([gen], skip_special_tokens=True)[0]
        predictions = tok.encode(predicted_string)
        truncated_prediction = []
        for t in predictions:
            if t != tok.eos_token_id:
                truncated_prediction.append(t)
            else:
                break
        ar_list.append(tok.convert_ids_to_tokens(truncated_prediction, skip_special_tokens=True))
    from nltk.translate.bleu_score import corpus_bleu
    return ([corpus_bleu(t_list, tf_list, weights=w) for w in WEIGHTS],
            [corpus_bleu(t_list, ar_list, weights=w) for w in WEIGHTS])


def self_test():
    tok = load_tokenizer()
    enc = tok.encode
    # 1. BART subword tokens (pins the tokenizer)
    assert string_tokens(tok, "The cat sat on the mat.") == ["The", "Ġcat", "Ġsat", "Ġon", "Ġthe", "Ġmat", "."]
    assert string_tokens(tok, "The cat sat.") == ["The", "Ġcat", "Ġsat", "."]
    # 2. hand-computed corpus BLEU-1: all hypothesis tokens match, brevity penalty exp(1 - r/c)
    r1, h1 = string_tokens(tok, "The cat sat on the mat."), string_tokens(tok, "The cat sat.")
    assert abs(corpus_scores([r1], [h1])[0] - math.exp(1 - 7 / 4)) < 1e-12
    r2 = string_tokens(tok, "A dog ran.")
    assert abs(corpus_scores([r1, r2], [h1, r2])[0] - math.exp(1 - 11 / 8)) < 1e-12
    # 3. TF cut at the first </s>; targets keep everything but special tokens (pads, <s>, </s>)
    junk = enc(" dog barked")[1:-1]
    assert tf_tokens(tok, enc("The cat") + junk) == ["The", "Ġcat"]
    assert target_tokens(tok, enc("The cat") + [tok.pad_token_id] * 3) == ["The", "Ġcat"]
    # 4. score() on files written the way Wang's eval and the shim write them == NeuSpeech's lines transcribed
    pad = tok.pad_token_id
    targets = [enc("The cat sat on the mat.") + [pad] * 4, enc("A dog ran.") + [pad] * 7,
               enc("He was born in Württemberg, Germany.") + [pad]]
    tf_pred = [enc("The cat sat.") + junk, enc("A dog ran away.") + junk, enc("He was born in Germany")]
    ar_gen = [[2] + enc("The cat sat on a mat."), [2] + enc("Dog ran."), [2] + enc("He was.")]
    want_tf, want_ar = neuspeech_transcription(tok, targets, tf_pred, ar_gen)
    with tempfile.TemporaryDirectory() as d:
        for mode, preds, want in (("tf", tf_pred, want_tf), ("ar", ar_gen, want_ar)):
            txt, ids = os.path.join(d, f"{mode}.txt"), os.path.join(d, f"{mode}.jsonl")
            with open(txt, "w") as f, open(ids, "w") as g:
                for t, p in zip(targets, preds):
                    f.write("start####\nPredicted: " + tok.batch_decode([p], skip_special_tokens=True)[0] + "\n")
                    f.write("True: " + tok.batch_decode([t], skip_special_tokens=True)[0] + "\nend####\n\n\n")
                    g.write(json.dumps({"kind": "target", "ids": t}) + "\n")
                    g.write(json.dumps({"kind": "prediction", "ids": p}) + "\n")
            got = score(txt, mode, ids, tok)
            assert [got["bleu1"], got["bleu2"], got["bleu3"], got["bleu4"]] == want, (mode, got, want)
            assert got["strings_equal_decoded_ids"] == 3 and got["predictions_from"] == "ids"
            if mode == "ar":  # without the ids file, AR from the strings is still exact
                assert score(txt, mode, None, tok)["bleu1"] == want[0]
    print("bleu_matched self-test: ok")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--txt", required=True)
    s.add_argument("--mode", choices=["tf", "ar"], required=True)
    s.add_argument("--ids", default=None)
    s.add_argument("--out", required=True)
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        self_test()
        return
    res = score(args.txt, args.mode, args.ids)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("bleu1", "n", "targets_from", "predictions_from")}))


if __name__ == "__main__":
    sys.exit(main())
