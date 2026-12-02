"""Run CIFAR-10 image classification or verify an exported ONNX model on CPU."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def preprocess(image_path):
    """Match notebook evaluation normalization; resize non-CIFAR images to 32x32."""
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, help="omit to verify reference.npz")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/model.onnx")
    parser.add_argument("--reference", type=Path, default=ROOT / "artifacts/reference.npz")
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--runs", type=positive_int, default=1)
    parser.add_argument("--warmup", type=positive_int, default=3)
    args = parser.parse_args()

    required = [args.model, args.image if args.image is not None else args.reference]
    for path in required:
        if not path.is_file():
            parser.error(f"File not found: {path}")

    expected = None
    if args.image is not None:
        x = preprocess(args.image)
    else:
        with np.load(args.reference, allow_pickle=False) as reference:
            x = np.ascontiguousarray(reference["input"], dtype=np.float32)
            expected = reference["logits"]
        if x.shape != (1, 3, 32, 32) or expected.shape != (1, 10):
            parser.error("Reference must contain input (1,3,32,32) and logits (1,10).")

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(
        str(args.model), sess_options=options, providers=["CPUExecutionProvider"]
    )
    feed = {session.get_inputs()[0].name: x}
    for _ in range(args.warmup):
        session.run(None, feed)

    timings = []
    for _ in range(args.runs):
        start = perf_counter()
        logits = session.run(None, feed)[0]
        timings.append((perf_counter() - start) * 1000)

    if logits.shape != (1, 10) or not np.isfinite(logits).all():
        raise ValueError("Expected finite CIFAR-10 logits with shape (1,10).")
    if expected is not None:
        np.testing.assert_allclose(logits, expected, rtol=1e-3, atol=1e-4)
        print("PASS: device outputs match the PyTorch reference.")
        print("Synthetic reference input verifies execution, not classification accuracy.")
    else:
        index = int(logits[0].argmax())
        print(f"Prediction: {CLASSES[index]} (class index {index})")

    print(f"Provider: {session.get_providers()}; CPU threads: {args.threads}")
    print(f"Inference only, after {args.warmup} warmups; runs: {args.runs}")
    print(f"Mean: {np.mean(timings):.2f} ms; P95: {np.percentile(timings, 95):.2f} ms")


if __name__ == "__main__":
    main()
