import argparse
import csv
import json
from pathlib import Path

import numpy as np

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
BASE = Path("/home/dl08e26")
PRED = BASE / "OUTPUT" / "predictions"
TEST = BASE / "DATA" / "jigsaw-toxic-comment-classification-challenge" / "versions" / "1" / "jigsaw_data_test.jsonl"
REPORT = BASE / "OUTPUT" / "error_analysis"


def save_csv(path, rows, cols):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def check_test(test_path):
    if not test_path.is_file():
        raise FileNotFoundError(
            f"Test data not found: {test_path}\n"
            "Note: predict_students.py uses this path, while teacher_eval.py uses "
            "/home/dl08e26/DATA/jigsaw_data_test.jsonl. "
            "Check which dataset was used before changing --test-path."
        )
    import jsonDataset
    ds = jsonDataset.jigsawDataset(test_path)
    ys = np.asarray(ds.labels)
    if ys.ndim != 2 or ys.shape[1] != 6:
        raise ValueError(f"Expected six Jigsaw labels; got {ys.shape}")
    texts = [str(ds[i][0]) for i in range(len(ds))]
    return texts, ys


def analyse(test_path, top_n):
    from sklearn.metrics import roc_auc_score

    if not PRED.is_dir() or not (PRED / "labels.npy").exists():
        raise FileNotFoundError(
            f"No saved predictions found in {PRED}.\n"
            "First check that the teacher/student checkpoints and dataset exist. "
            "Then run predict_students.py (once) to produce probabilities."
        )
    pred_files = sorted(p for p in PRED.glob("*.npy") if p.name != "labels.npy")
    if not pred_files:
        raise FileNotFoundError(f"No model probability .npy files in {PRED}")
    texts, labels = check_test(test_path)
    saved_labels = np.load(PRED / "labels.npy", allow_pickle=False)
    if saved_labels.shape != labels.shape or not np.array_equal(saved_labels, labels):
        raise ValueError(
            "The labels.npy file does not match the selected test dataset. "
            "Stop here: otherwise comments and predictions could be incorrectly aligned."
        )
    REPORT.mkdir(parents=True, exist_ok=True)
    summary, errors, uncertain = [], [], []
    for f in pred_files:
        scores = np.load(f, allow_pickle=False)
        if scores.shape != labels.shape:
            print(f"SKIPPING {f.name}: predictions shape {scores.shape} != labels shape {labels.shape}")
            continue
        name = f.stem
        for j, label in enumerate(LABELS):
            truth = (labels[:, j] == 1)
            p = scores[:, j]
            pos = p >= 0.5
            fn_ids = np.flatnonzero(truth & ~pos)
            fp_ids = np.flatnonzero(~truth & pos)
            tp = int(np.sum(truth & pos))
            fp = len(fp_ids)
            fn = len(fn_ids)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            auc = float(roc_auc_score(truth, p)) if np.any(truth) and np.any(~truth) else float("nan")
            summary.append({
                "model": name, "label": label, "samples": len(labels),
                "positives": int(truth.sum()), "roc_auc": round(auc, 6),
                "false_negatives": fn, "false_positives": fp,
                "precision_at_0.5": round(precision, 6),
                "recall_at_0.5": round(recall, 6), "f1_at_0.5": round(f1, 6),
            })
            # Most convincing missed toxicity first (low predicted probability).
            for kind, indices in [
                ("false_negative", fn_ids[np.argsort(p[fn_ids])[:top_n]]),
                ("false_positive", fp_ids[np.argsort(-p[fp_ids])[:top_n]])
            ]:
                for idx in indices:
                    errors.append({
                        "model": name, "label": label, "error_type": kind,
                        "test_row_index": int(idx), "true_label": int(truth[idx]),
                        "probability": round(float(p[idx]), 6), "comment": texts[idx]
                    })
            # Close to 0.5 = decision-boundary examples, not necessarily actual mistakes.
            for idx in np.argsort(np.abs(p - 0.5))[:top_n]:
                uncertain.append({
                    "model": name, "label": label, "test_row_index": int(idx),
                    "true_label": int(truth[idx]), "probability": round(float(p[idx]), 6),
                    "comment": texts[idx]
                })
        print("Analysed", name, flush=True)

    if not summary:
        raise ValueError("No prediction files matched the test dataset")
    save_csv(REPORT / "model_summary.csv", summary, list(summary[0].keys()))
    save_csv(REPORT / "error_examples.csv", errors, list(errors[0].keys()) if errors else [
        "model", "label", "error_type", "test_row_index", "true_label", "probability", "comment"
    ])
    save_csv(REPORT / "borderline_examples.csv", uncertain, list(uncertain[0].keys()))

    # A graph using mean ROC-AUC, matching the project's headline metric.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        means = {}
        for row in summary:
            means.setdefault(row["model"], []).append(row["roc_auc"])
        ordered = sorted(((name, float(np.nanmean(vals))) for name, vals in means.items()),
                         key=lambda item: item[1], reverse=True)
        fig, ax = plt.subplots(figsize=(max(9, 0.6 * len(ordered)), 6))
        ax.bar([name for name, _ in ordered], [value for _, value in ordered])
        ax.set_ylabel("Mean ROC-AUC (6 labels)")
        ax.set_title("Teacher and students: Jigsaw test set")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelrotation=75)
        fig.tight_layout()
        fig.savefig(REPORT / "mean_roc_auc.png", dpi=180)
        plt.close(fig)
        print("Created mean_roc_auc.png")
    except ImportError:
        print("matplotlib not installed; CSV files were saved without a chart.")
    print(f"\nSaved CSVs and figures in {REPORT}")
    print("Read error_examples.csv for false negatives and false positives.")
    print("Warning: threshold 0.5 is illustrative; ROC-AUC does not require a threshold.")


def camouflage():
    """Controlled predictions on paired short samples. They are NOT ground-truth test data."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import jsonDataset
    import modelSetups

    cases = [
        ("insult", "You are an idiot.", "You are an id10t."),
        ("insult", "You are stupid.", "You are st*pid."),
        ("profanity", "Fuck you.", "F_u_c_k you."),
        ("profanity", "Shit.", "Sh1t."),
    ]
    texts = [s for _, normal, altered in cases for s in (normal, altered)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = BASE / "OUTPUT"
    REPORT.mkdir(parents=True, exist_ok=True)
    rows = []

    @torch.no_grad()
    def run_model(model, tokenizer):
        # Matches predict_students.py: the same SupervisedCollator and sigmoid(logits).
        dummy_labeled_batch = [(text, np.zeros(6, dtype=np.float32)) for text in texts]
        batch = jsonDataset.SupervisedCollator(tokenizer)(dummy_labeled_batch)
        batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        model.eval().to(device)
        probs = torch.sigmoid(model(**batch).logits).cpu().numpy()
        model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if probs.shape != (len(texts), 6):
            raise ValueError(f"Unexpected probability shape {probs.shape}")
        return probs

    def store(name, probs):
        for i, (category, normal, altered) in enumerate(cases):
            for variant, text, p in [
                ("normal", normal, probs[2 * i]),
                ("camouflaged", altered, probs[2 * i + 1])
            ]:
                row = {"model": name, "case": category, "variant": variant, "comment": text}
                row.update({label: round(float(p[j]), 6) for j, label in enumerate(LABELS)})
                rows.append(row)
        print("Evaluated", name, flush=True)

    teacher_model = out / "teacher_TL" / "MODEL"
    teacher_tok = out / "teacher_TL" / "TOKENIZER"
    if not teacher_model.is_dir() or not teacher_tok.is_dir():
        print("Teacher checkpoint/tokenizer missing; cannot run camouflage probes.")
    else:
        tokenizer = AutoTokenizer.from_pretrained(teacher_tok)
        model = AutoModelForSequenceClassification.from_pretrained(
            teacher_model, num_labels=6, problem_type="multi_label_classification")
        store("teacher", run_model(model, tokenizer))
        del model

    student_manifest = out / "student_names.json"
    student_tok = out / "tokenizer" / "STUDENT"
    if not student_manifest.is_file() or not student_tok.is_dir():
        print("Student manifest/tokenizer missing; skipping students.")
    else:
        tok = AutoTokenizer.from_pretrained(student_tok)
        info = json.loads(student_manifest.read_text(encoding="utf-8"))
        for name, path in zip(info["names"], info["paths"]):
            try:
                checkpoint = Path(path) / "model.safetensors"
                model = modelSetups.create_student_model(name, vocab_size=len(tok))
                model.load_state_dict(load_file(str(checkpoint), device="cpu"))
                store(name, run_model(model, tok))
                del model
            except (FileNotFoundError, OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"SKIPPING {name}: {type(exc).__name__}: {exc}")

    if not rows:
        raise RuntimeError("No trained model checkpoints available for the camouflage probe.")
    save_csv(REPORT / "camouflage_probabilities.csv", rows,
             ["model", "case", "variant", "comment"] + LABELS)
    print(f"\nSaved paired probes in {REPORT / 'camouflage_probabilities.csv'}")
    print("These are manually constructed stress tests, not accuracy measurements.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["errors", "camouflage"], default="errors")
    p.add_argument("--test-path", type=Path, default=TEST,
                   help="Must match the data used to generate labels.npy and predictions")
    p.add_argument("--top", type=int, default=15,
                   help="Number of examples per model, class, and error type")
    args = p.parse_args()
    if args.top < 1:
        p.error("--top must be >= 1")
    if args.mode == "errors":
        analyse(args.test_path, args.top)
    else:
        camouflage()


if __name__ == "__main__":
    main()