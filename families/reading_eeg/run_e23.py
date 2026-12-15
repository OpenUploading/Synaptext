"""E2.3: EEG-To-Text (Wang & Ji) with the published recipe: ZuCo 1.0 SR + NR plus ZuCo 2.0 NR (task1_task2_taskNRv2).

The same pipeline as E2.2 (run_e22.main): upstream train_decoding.py --one_step --pretrained (step 2 only, SGD lr
5e-7, 30 epochs, batch 32, lowest dev loss), 3 seeds, and per checkpoint the upstream eval_decoding.py in 8 cells:
teacher forcing (tf) or autoregressive beam search (ar) x EEG / noise (C1) / zero (C2) / shuffled (C3). Only the
task set differs: Wang & Ji's best row trains on SR v1.0 + NR v1.0 + NR v2.0, which needs ZuCo 2.0's task1 NR
pickle (preprocess.sh task2-NR-2.0, the unmodified upstream converter v2).
The split is upstream's unique_sent: each task's sentence list cut 80/10/10 in file order (held-out unit: sentence
slot within a task; no cross-task guard, see E2.5). It is not sentence-disjoint within NRv2: ZuCo 2.0 NR presents 6
sentences twice, so 3 of NRv2's 36 unique test sentences are in its own training split (cross_task_overlap's
in_own_task_train; SPEC.md §2.1 pitfall 6). Subjects: ZuCo 1.0's 12 for SR and NR, ZuCo 2.0's 18 for NRv2.

Target (pipeline/published/targets.csv wang-e23-tf-bleu1, SPEC.md T1): Wang & Ji arXiv 2112.02690 (v1 and v3) Table 3, row
"SR v1.0 + NR v1.0 + NR v2.0" (10710 training samples): BLEU-1 40.1, BLEU-2 23.1, BLEU-3 12.5, BLEU-4 6.8 (%).
Criteria (SPEC.md §6 step 3): tf_eeg BLEU-1 within 2 points of 40.1 (registry target wang-e23-tf-bleu1, the
experiment's tolerance_points 2.0) and tf_eeg BLEU-4 within 1 point of 6.8 (wang-e23-tf-bleu4, whose own
tolerance_points 1.0 `synaptext report` applies). The runner checks both as well.
Metric: the paper names no scorer. The code of the paper's time (MikeWangWZHL/EEG-To-Text@9e8b99c, 2021-07-30,
eval_decoding.py) teacher-forces and scores NLTK corpus_bleu on BART subword tokens: targets via
convert_ids_to_tokens(skip_special_tokens=True), predictions = argmax ids cut at the first </s>, the same four
weights. That is bleu_matched.py's tf mode exactly, so the criteria read bleu1_nltk_bpe / bleu4_nltk_bpe of tf_eeg
(from the ids the shim records). The pinned a07cf91 trains as 9e8b99c did: train_decoding.py, data.py, both
converters and BrainTranslator.forward differ only in paths, comments, the sentiment-label lookup and the added
generate(). Wang's later torchmetrics word BLEU is reported beside it as bleu1..bleu4.
Data note: Wang's loader logs more training rows than the paper's Table 2 lists for ZuCo 1.0 (E2.2 seed 312:
SR 3609 vs 3391, NR 2645 vs 2406, TSR 3697 vs 3372), with the converter and loader logic unchanged since the
paper. The record carries this run's split_sizes next to PAPER_TRAIN_ROWS.
There is no chance level for generated text; the nulls are the noise / zero / shuffled inputs on the same
checkpoint.

Raw output: $SYNAPTEXT_RUNS/reading_eeg/eeg_to_text_wang_e23/<run_id>/; record: results/reading_eeg/
eeg_to_text_wang_e23/<run_id>.json (with --smoke the record stays in the raw directory).

Usage (every option of run_e22 applies):
  synaptext run E2.3 --gpu <card> -- --device cuda          # full run, about 1-2 h per seed on an A100
  synaptext run E2.3 --gpu <card> -- --device cuda --resume <run_id>
  smoke (it trains, so on a GPU): synaptext run E2.3 --gpu <card> -- --device cuda --smoke --pickle-root <mini pickles> \
      --epochs 1 --seeds 312
  CPU (no model): python -m families.reading_eeg.run_e23 --device cpu --resume <run_id>   # re-scores a finished run only
"""
from families.reading_eeg import run_e22 as R

METHOD = "eeg_to_text_wang_e23"
TASK_NAME = "task1_task2_taskNRv2"
# pipeline/published/targets.csv wang-e23-tf-bleu1 and wang-e23-tf-bleu4 (a test checks both match)
TARGETS = {"bleu1_nltk_bpe": (0.401, 2.0), "bleu4_nltk_bpe": (0.068, 1.0)}  # metric: (fraction, tolerance points)
TARGET_METRIC = "bleu1_nltk_bpe"
TOLERANCE_POINTS = 2.0
# Wang & Ji Table 2 / Table 3 training samples (the paper gives no dev counts); 10710 is Table 3's figure,
# while Table 2's three rows sum to 10253
PAPER_TRAIN_ROWS = {"task1": 3391, "task2": 2406, "taskNRv2": 4456, "table3_total": 10710}


def criteria(summary: dict, gaps: dict) -> dict:
    tf = summary.get("tf_eeg", {})
    out = {}
    for key, (target, tol) in TARGETS.items():
        got = tf.get(key)
        if got is not None:
            out[f"tf_{key}_within_{tol:g}_points_of_{100 * target:.1f}"] = abs(100 * (got - target)) <= tol
    out.update(R.control_criteria(summary, gaps, TARGET_METRIC))
    return out


SPEC = {
    "experiment": "E2.3", "method": METHOD, "task_name": TASK_NAME, "tag": "e23",
    "dataset": ("ZuCo 1.0 (OSF q3zws) SR + NR and ZuCo 2.0 (OSF 2urht) task1 NR, Wang v1/v2 pickles "
                "(families/reading_eeg/preprocess.sh task1-SR task2-NR task2-NR-2.0)"),
    "metric": ("bleu*_nltk_bpe: NLTK corpus_bleu on BART subword tokens, the scorer of Wang's eval at the paper's "
               "time (9e8b99c) and of NeuSpeech's eval (bleu_matched.py; the criteria read tf_eeg bleu1_nltk_bpe "
               "and bleu4_nltk_bpe); bleu*: Wang eval's torchmetrics BLEUScore on words; ROUGE-1, WER from Wang's "
               "eval; all fractions, corpus level"),
    "notes": ("Recipe and split are the paper's (task1_task2_taskNRv2, unique_sent, Wang's lr 5e-7); the TF target "
              "reflects the teacher-forced evaluation of the original code. split_sizes are this run's loader "
              "counts; paper_train_rows are Wang & Ji's Table 2/3 figures."),
    "criteria": criteria,
    "extra": {"paper_train_rows": PAPER_TRAIN_ROWS},
}


if __name__ == "__main__":
    R.main(SPEC)
