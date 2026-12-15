"""Text upstream's MEG-XL evaluation writes, for the E4.3 tests (tests/test_listening_meg.py, tests/test_megxl_resume.py):
final_results.txt and the epoch blocks of its log, in the formats of evaluate_criss_cross_word_classification.py at
97da041 (logger lines, "Epoch N/50", "[Retrieval S] Test top-10: x, balanced: y", "Saved prediction embeddings
artifact: <path>"). Not a test module."""
import numpy as np

from families.listening_meg import run_megxl as rx


def _top10(pred, labels, vocab, size):
    keep = labels < size
    p, y = pred[keep], labels[keep]
    pn = p / np.linalg.norm(p, axis=1, keepdims=True)
    vn = vocab[:size] / np.linalg.norm(vocab[:size], axis=1, keepdims=True)
    return float((np.argsort(-(pn @ vn.T), axis=1, kind="stable")[:, :10] == y[:, None]).any(1).mean())


def printed_metrics(pred, labels, vocab) -> dict:
    """The four accuracies upstream both logs per epoch and writes to final_results.txt, for these predictions."""
    return {"top10_accuracy_retrieval50": _top10(pred, labels, vocab, 50),
            rx.METRIC: rx.balanced_topk(pred, labels, vocab),
            "top10_accuracy_retrieval250": _top10(pred, labels, vocab, 250),
            "balanced_top10_accuracy_retrieval250": rx.balanced_topk(pred, labels, vocab, size=250)}


def upstream_text(pred, labels, vocab, metric=None, best=3, epochs=5, extra_npz_epoch=None, out="/runs/seed"):
    """(final_results.txt, log) of a run whose best validation epoch is `best` of `epochs`. Epochs 1..best each improve
    validation, so each saves the best-epoch npz files; extra_npz_epoch adds such a save in another epoch (a save cut
    off before checkpoint_latest.pt, then not repeated). The best epoch logs the printed accuracies, `metric` in place
    of the balanced retrieval-50 one when given; other epochs log lower ones."""
    m = printed_metrics(pred, labels, vocab)
    if metric is not None:
        m[rx.METRIC] = metric
    n50, n250, n = int(np.sum(labels < 50)), int(np.sum(labels < 250)), len(labels)
    final = ("CrissCross Word Classification - Test Results at Best Validation Epoch\n" + "=" * 60 + "\n\nloss: 3.4298\n"
             f"top10_accuracy_retrieval50: {m['top10_accuracy_retrieval50']:.4f}\n"
             f"n_samples_retrieval50: {n50:.4f}\nn_skipped_retrieval50: {n - n50:.4f}\n"
             f"{rx.METRIC}: {m[rx.METRIC]:.4f}\n"
             f"top10_accuracy_retrieval250: {m['top10_accuracy_retrieval250']:.4f}\n"
             f"n_samples_retrieval250: {n250:.4f}\nn_skipped_retrieval250: {n - n250:.4f}\n"
             f"balanced_top10_accuracy_retrieval250: {m['balanced_top10_accuracy_retrieval250']:.4f}\n")
    pre = "[2026-12-09 06:55:52,000][__main__][INFO] - "
    saves = set(range(1, best + 1)) | ({extra_npz_epoch} if extra_npz_epoch else set())
    log = []
    for e in range(1, epochs + 1):
        d = m if e == best else {k: v - 0.01 * abs(e - best) for k, v in m.items()}
        log += [pre, f"Epoch {e}/50", "Training: 100%|##########| 6016/6016", f"{pre}  Train loss: 2.5000",
                f"{pre}  [Retrieval 50] Val top-10: 0.5000, balanced: 0.4000 (n={n50})",
                f"{pre}  [Retrieval 50] Test top-10: {d['top10_accuracy_retrieval50']:.4f}, "
                f"balanced: {d[rx.METRIC]:.4f}",
                f"{pre}  [Retrieval 50] Test/Sherlock1 top-10: 0.1234, balanced: 0.1234 (n=5)",
                f"{pre}  [Retrieval 250] Val top-10: 0.3000, balanced: 0.2000 (n={n250})",
                f"{pre}  [Retrieval 250] Test top-10: {d['top10_accuracy_retrieval250']:.4f}, "
                f"balanced: {d['balanced_top10_accuracy_retrieval250']:.4f}",
                f"{pre}  Primary validation metric (balanced_top10_accuracy_retrieval250): 0.2000"]
        if e in saves:
            log += [f"{pre}Saved prediction embeddings artifact: {out}/best_val_predictions.npz",
                    f"{pre}Saved prediction embeddings artifact: {out}/best_test_predictions.npz",
                    f"{pre}Saved subject embeddings artifact: {out}/best_subject_embeddings.npz",
                    f"{pre}Saved prediction embeddings artifact: {out}/best_test_random_noise_predictions.npz"]
        if e == best:
            log += [f"{pre}  Saved best model (balanced_top10_accuracy_retrieval250: val=0.2000, test=0.2000)"]
    return final, "\n".join(log) + "\n"
