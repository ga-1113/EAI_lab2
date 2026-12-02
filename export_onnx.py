"""Export the fine-tuned, pruned CIFAR-10 ResNet50 and verify its outputs."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "model_prune_finetune.pth"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from models.resnet import ResNet50

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict) or not {"cfg", "state_dict"} <= checkpoint.keys():
        parser.error("Checkpoint must contain 'cfg' and 'state_dict'. Use the pruned/fine-tuned checkpoint.")

    model = ResNet50(num_classes=10, cfg=checkpoint["cfg"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    torch.manual_seed(0)
    x = torch.randn(1, 3, 32, 32)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "model.onnx"
    torch.onnx.export(
        model,
        (x,),
        str(model_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    onnx.checker.check_model(str(model_path))

    with torch.inference_mode():
        expected = model(x).numpy()
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)

    reference_path = args.output_dir / "reference.npz"
    np.savez(reference_path, input=x.numpy(), logits=expected)
    print("PASS: ONNX outputs match PyTorch (rtol=1e-3, atol=1e-4).")
    print(f"Model: {model_path} ({model_path.stat().st_size / 2**20:.2f} MiB)")
    print(f"Reference: {reference_path}")
    print("The reference uses synthetic input; it does not measure accuracy.")


if __name__ == "__main__":
    main()
