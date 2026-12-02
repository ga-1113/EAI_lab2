"""Evaluate the exported ONNX model and save presentation figures on a headless server.

Uses the existing, checksum-verified CIFAR-10 Python test batch; never downloads data.
Example: python make_demo_results.py --limit 1000
Omit --limit to evaluate all 10,000 test images. Inference uses CPU, batch size 1.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import platform
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from infer import CLASSES, MEAN, STD

ROOT = Path(__file__).resolve().parent
TEST_MD5 = "40351d587109b95175f43aff81a1287e"
NAVY, TEAL, BROWN = "#12334D", "#008B9C", "#B47E52"


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def load_test_data(path):
    # Verify the original archive member before loading its pickle contents.
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != TEST_MD5:
        raise ValueError(f"CIFAR-10 test_batch checksum mismatch: {path}")
    batch = pickle.loads(raw, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(batch[b"labels"], dtype=np.int64)
    if images.shape != (10000, 32, 32, 3) or labels.shape != (10000,):
        raise ValueError("Expected the original CIFAR-10 test split (10,000 images).")
    return images, labels


def preprocess_array(image):
    x = (image.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def checked_logits(session, input_name, x):
    logits = np.asarray(session.run(None, {input_name: x})[0])
    if logits.shape != (1, 10) or not np.isfinite(logits).all():
        raise ValueError("Expected finite model logits with shape (1, 10).")
    return logits


def evaluate(session, images, labels, warmup):
    input_name = session.get_inputs()[0].name
    x = preprocess_array(images[0])
    for _ in range(warmup):
        checked_logits(session, input_name, x)
    predictions, timings = [], []
    for i, image in enumerate(images):
        x = preprocess_array(image)
        start = perf_counter()
        raw = session.run(None, {input_name: x})[0]
        elapsed_ms = (perf_counter() - start) * 1000
        logits = np.asarray(raw)
        if logits.shape != (1, 10) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid model logits at test index {i}.")
        predictions.append(int(logits[0].argmax()))
        timings.append(elapsed_ms)
        if (i + 1) % 100 == 0 or i + 1 == len(images):
            print(f"Evaluated {i + 1}/{len(images)} images", flush=True)
    predictions = np.asarray(predictions)
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    return predictions, np.asarray(timings), confusion


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def save_figures(images, labels, predictions, confusion, summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": NAVY,
                        "axes.labelcolor": NAVY, "font.size": 12})
    count = min(12, len(images))
    fig, axes = plt.subplots(3, 4, figsize=(16, 9))
    fig.suptitle("Image Classification with the Pruned Model", fontsize=25,
                 fontweight="bold", color=BROWN, y=0.97)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= count:
            continue
        correct = labels[i] == predictions[i]
        ax.imshow(images[i], interpolation="nearest")
        ax.set_title(f"Test image #{i}\nTrue: {CLASSES[labels[i]]}", fontsize=12)
        ax.text(0.5, -0.08,
                f"Pred: {CLASSES[predictions[i]]}  ({'correct' if correct else 'incorrect'})",
                transform=ax.transAxes, ha="center", fontsize=11,
                color=TEAL if correct else "#B74438")
    fig.text(0.5, 0.025,
             f"First {count} test images, without sample filtering. "
             "ONNX Runtime CPU, batch size 1.", ha="center", fontsize=12)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.09,
                        hspace=0.65, wspace=0.3)
    fig.savefig(output / "01_predictions.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(confusion, cmap="Blues")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES,
           yticklabels=CLASSES, xlabel="Predicted class", ylabel="True class")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    threshold = confusion.max() / 2
    for row in range(10):
        for col in range(10):
            ax.text(col, row, str(confusion[row, col]), ha="center", va="center",
                    color="white" if confusion[row, col] > threshold else NAVY,
                    fontsize=11)
    ax.set_title(f"CIFAR-10 Confusion Matrix\n{len(labels):,} test images, counts",
                 fontsize=20, color=BROWN, pad=20)
    fig.colorbar(im, ax=ax, label="Number of images", shrink=0.8)
    fig.tight_layout()
    fig.savefig(output / "02_confusion_matrix.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.06, 0.9, "ONNX CPU Deployment Results", fontsize=28,
             fontweight="bold", color=BROWN)
    metrics = [
        ("Classification accuracy", f"{summary['accuracy_percent']:.2f}%"),
        ("ONNX model size", f"{summary['model_size_mib']:.2f} MiB"),
        ("Mean inference latency", f"{summary['mean_inference_ms']:.2f} ms"),
        ("P95 inference latency", f"{summary['p95_inference_ms']:.2f} ms"),
    ]
    for (x, y), (label, value) in zip(
            [(0.07, 0.71), (0.55, 0.71), (0.07, 0.43), (0.55, 0.43)], metrics):
        fig.text(x, y, label, fontsize=18)
        fig.text(x, y - 0.1, value, fontsize=37, fontweight="bold", color=TEAL)
    lines = [f"Evaluation: {summary['evaluation_scope']}",
             f"CPU: {summary['cpu']}",
             f"CPU threads: {summary['threads']}    Batch size: 1    "
             f"Warmup runs: {summary['warmup_runs']}",
             "Latency excludes preprocessing, model loading and figure generation."]
    for y, line in zip([0.23, 0.185, 0.14, 0.095], lines):
        fig.text(0.07, y, line, fontsize=12)
    fig.savefig(output / "03_deployment_results.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/model.onnx")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/ppt_demo")
    parser.add_argument("--limit", type=positive_int,
                        help="evaluate the first N test images; default: all 10,000")
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--warmup", type=positive_int, default=10)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"ONNX model not found: {args.model}. Run export_onnx.py first.")
    test_file = args.data_dir / "cifar-10-batches-py/test_batch"
    if not test_file.is_file():
        parser.error(f"CIFAR-10 test data not found: {test_file}")
    if args.limit is not None and args.limit > 10000:
        parser.error("--limit must not exceed the 10,000-image test split")

    import onnxruntime as ort
    images, labels = load_test_data(test_file)
    limit = args.limit or len(labels)
    images, labels = images[:limit], labels[:limit]
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    predictions, timings, confusion = evaluate(session, images, labels, args.warmup)
    correct = int((predictions == labels).sum())
    scope = ("Full CIFAR-10 test split (10,000 images)" if limit == 10000 else
             f"First {limit:,} of 10,000 CIFAR-10 test images (subset)")
    summary = {
        "model": str(args.model.resolve()),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "model_size_mib": args.model.stat().st_size / 2**20,
        "evaluation_scope": scope, "sample_count": limit,
        "correct_count": correct, "accuracy_percent": correct / limit * 100,
        "mean_inference_ms": float(timings.mean()),
        "p95_inference_ms": float(np.percentile(timings, 95)),
        "latency_scope": "session.run only, after warmup; different images, batch size 1",
        "threads": args.threads, "warmup_runs": args.warmup, "batch_size": 1,
        "cpu": cpu_name(), "platform": platform.platform(),
        "onnxruntime_version": ort.__version__, "numpy_version": np.__version__,
        "execution_providers": session.get_providers(),
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n",
                                        encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["test_index", "true_class", "predicted_class", "correct",
                         "inference_ms"])
        for i, (true, pred, elapsed) in enumerate(zip(labels, predictions, timings)):
            writer.writerow([i, CLASSES[true], CLASSES[pred], bool(true == pred),
                             f"{elapsed:.6f}"])
    save_figures(images, labels, predictions, confusion, summary, output)
    print(f"\n{scope}\nAccuracy: {correct}/{limit} "
          f"({summary['accuracy_percent']:.2f}%)\n"
          f"CPU inference: mean {summary['mean_inference_ms']:.2f} ms, "
          f"P95 {summary['p95_inference_ms']:.2f} ms\n"
          f"Presentation figures and raw measurements: {output.resolve()}")


if __name__ == "__main__":
    main()
