"""Generate standalone server scripts/notebooks from the completed Lab 2 notebooks."""

import argparse
import ast
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ("sparsity_train", "modelprune", "train_prune_model")
PATHS = {
    "WEIGHT_PATH": "original_model_best.pth",
    "PRUNE_PATH": "model_prune.pth",
    "PRUNE_FINETUNE_PATH": "model_prune_finetune.pth",
}


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def bootstrap(device, threads):
    return f'''from pathlib import Path
import os
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (PROJECT_ROOT / "models/resnet.py").is_file():
    PROJECT_ROOT = PROJECT_ROOT.parent
if not (PROJECT_ROOT / "models/resnet.py").is_file():
    raise RuntimeError("Launch this notebook from the repository or server_notebooks folder.")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)
requested_device = {device!r}
if requested_device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA requested but unavailable. Check the PyTorch GPU installation.")
device = torch.device("cuda" if requested_device == "auto" and torch.cuda.is_available() else ("cpu" if requested_device == "auto" else requested_device))
CUDA = device.type == "cuda"
torch.set_num_threads({threads})
torch.manual_seed(1)
print("Device:", device, "PyTorch:", torch.__version__, flush=True)
'''


def adapt(source, name, args):
    if "from google.colab import drive" in source or "%cd " in source:
        return "# Server paths are configured in the first cell.\n"
    if "os.listdir('/content/drive/MyDrive/')" in source:
        return "# No Google Drive is needed on the server.\n"
    source = re.sub(r"(?m)^!pip install .*?$", "# Dependencies are installed via requirements-train.txt.", source)
    for variable, filename in PATHS.items():
        source = re.sub(
            rf"(?m)^{variable}\s*=.*$",
            f"{variable} = str(CHECKPOINT_DIR / {filename!r})",
            source,
        )
    source = source.replace(".cuda()", ".to(device)")
    source = re.sub(r"(?m)^CUDA = True.*$", "CUDA = device.type == 'cuda'", source)
    source = source.replace("if(torch.cuda.is_available()):", "if CUDA:")
    source = source.replace('torch.device("cuda" if torch.cuda.is_available() else "cpu")', "device")
    source = re.sub(r"(?m)^TEST_BATCH_SIZE\s*=.*$", f"TEST_BATCH_SIZE = {args.test_batch_size}", source)
    epochs = args.epochs if name == "sparsity_train" else args.finetune_epochs
    source = re.sub(r"(?m)^EPOCHS\s*=.*$", f"EPOCHS = {epochs}", source)
    source = source.replace(
        "summary(model, input_size=(3, 32, 32))",
        "summary(model, input_size=(3, 32, 32), device=device.type)",
    )
    for variable in ("WEIGHT_PATH", "PRUNE_PATH"):
        source = source.replace(
            f"torch.load({variable})",
            f"torch.load({variable}, map_location=device, weights_only=True)",
        )
    source = source.replace(
        'print("NO CHECKPOINT FOUND")',
        'raise FileNotFoundError(f"Missing checkpoint: {WEIGHT_PATH}. Run sparsity_train first.")',
    )
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=positive_int, default=40)
    parser.add_argument("--finetune-epochs", type=positive_int, default=20)
    parser.add_argument("--test-batch-size", type=positive_int, default=100)
    parser.add_argument("--threads", type=positive_int, default=8)
    args = parser.parse_args()
    output_dir = ROOT / "server_notebooks"
    output_dir.mkdir(exist_ok=True)
    for name in NOTEBOOKS:
        notebook = json.loads((ROOT / f"{name}.ipynb").read_text(encoding="utf-8"))
        initial = bootstrap(args.device, args.threads)
        notebook["cells"].insert(0, {
            "cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": initial.splitlines(keepends=True),
        })
        sources = []
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = adapt("".join(cell["source"]), name, args)
            ast.parse(source)
            cell["source"] = source.splitlines(keepends=True)
            cell["outputs"] = []
            cell["execution_count"] = None
            cell["metadata"] = {}
            sources.append(source)
        notebook["metadata"].pop("colab", None)
        notebook["metadata"]["kernelspec"] = {
            "name": "eai-lab2", "display_name": "EAI Lab2", "language": "python",
        }
        (output_dir / f"{name}.ipynb").write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        # Standalone scripts stream training progress and save every plot on headless servers.
        plot_setup = f'''import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
PLOT_DIR = PROJECT_ROOT / "results" / {name!r}
PLOT_DIR.mkdir(parents=True, exist_ok=True)
_plot_counter = 0
def _save_plots(*args, **kwargs):
    global _plot_counter
    for number in plt.get_fignums():
        _plot_counter += 1
        plt.figure(number).savefig(PLOT_DIR / f"figure-{{_plot_counter:02d}}.png", bbox_inches="tight")
    plt.close("all")
plt.show = _save_plots
'''
        script = "# Generated by prepare_server.py; edit the source notebooks instead.\n"
        script += sources[0] + "\n" + plot_setup + "\n\n" + "\n\n".join(sources[1:])
        ast.parse(script)
        (output_dir / f"{name}.py").write_text(script + "\n", encoding="utf-8")
        print(f"Prepared server_notebooks/{name}.py and .ipynb")
    print("Run in order: sparsity_train.py -> modelprune.py -> train_prune_model.py")
    print("Training starts fresh. Checkpoints: checkpoints/; script plots: results/.")


if __name__ == "__main__":
    main()
