# Server 從零訓練到部署

此指南對應 x86-64 Linux、Python 3.13、RTX 3090、NVIDIA 535.230.02 驅動。先用一張 GPU 訓練；目前 notebooks 沒有多 GPU 平行訓練實作。

採用兩個虛擬環境：

| 環境 | 用途 | PyTorch |
|---|---|---|
| `.venv-train` | 稀疏訓練、剪枝、微調 | 2.7.1＋CUDA 11.8，torchvision 0.22.1 |
| `.venv-export` | ONNX 匯出與 CPU 推論驗證 | 2.9.1 CPU |

PyTorch 官方提供 2.7.1/cu118 與 torchvision 0.22.1 的 Python 3.13 Linux x86-64 wheel（glibc 2.28 以上）。新版 NVIDIA 驅動可執行較舊 CUDA runtime；選 cu118 可沿用既有 535 驅動。`nvidia-smi` 顯示的 CUDA 12.2 是驅動支援資訊，並不要求 PyTorch wheel 一定使用 CUDA 12.2。此專案使用預編譯套件，不需另裝完整 CUDA Toolkit。

## 1. 更新程式與建立訓練環境

進入已 clone 的 repo：

```bash
cd /path/to/EAI_lab2
git pull --ff-only

python3 --version
ldd --version
nvidia-smi

python3 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-train.txt
python -m pip check
```

若 `venv` 無法使用，先安裝與目前 Python 3.13 來源相符的 venv／ensurepip 支援。不要直接用 `sudo pip` 安裝到系統 Python。

**訓練環境不要安裝 `requirements-export.txt`**，該檔案要求較新的 PyTorch。ONNX 匯出留到獨立環境。

確認 GPU 可實際運算：

```bash
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import torch
import torchvision
print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('CUDA runtime:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'GPU unavailable; check the installed wheel and driver.'
print('GPU:', torch.cuda.get_device_name(0))
x = torch.randn(256, 256, device='cuda')
y = x @ x
torch.cuda.synchronize()
print('GPU matrix multiplication OK:', y.shape)
PY
```

預期顯示 CUDA available 為 True、GPU 為 RTX 3090、CUDA runtime 為 11.8。若失敗，先修正環境再開始長時間訓練。

## 2. 從零執行全部訓練

```bash
CUDA_VISIBLE_DEVICES=0 bash run_training.sh --device cuda
```

腳本依序執行：

1. `sparsity_train`：從隨機初始化開始訓練 40 epochs，另執行原 notebook 的三組 λ 比較實驗。
2. `modelprune`：載入第一階段權重，依原 notebook 設定剪枝（目前門檻比例 0.5），測試並儲存。
3. `train_prune_model`：載入剪枝權重，微調 20 epochs。

`RESUME=True` 在微調 notebook 的意思是「載入剪枝模型」，不是要求一開始就有訓練好的微調權重；第一階段會先建立需要的模型。

`prepare_server.py` 會產生 `server_notebooks/*.py` 與 `.ipynb`。它保留原 notebook 的訓練與剪枝邏輯，處理 Colab 移除、本機權重路徑、裝置選擇、checkpoint 載入裝置、CPU summary，以及將測試 batch size 預設降為 100。原始 notebooks 保留供開發使用。

產物如下：

```text
data/                                  # 第一次自動下載 CIFAR-10，需連外
checkpoints/original_model_best.pth     # 稀疏訓練最佳權重
checkpoints/model_prune.pth             # 剪枝權重與 cfg
checkpoints/model_prune_finetune.pth    # 微調最佳權重與 cfg
results/<stage>/figure-*.png            # 訓練／比較圖表
logs/<timestamp>/<stage>.log            # 即時訓練文字紀錄
server_notebooks/                      # 產生的 server 版本程式
```

這些訓練資料／產物預設不進 Git；請另外備份 `checkpoints/`。`artifacts/` 內的正式 ONNX 部署模型仍可提交。

如果透過 SSH 進行長時間訓練，建議在 `tmux` 工作階段中啟動（先確認 server 已安裝 tmux）：

```bash
tmux new -s eai-lab2
source .venv-train/bin/activate
CUDA_VISIBLE_DEVICES=0 bash run_training.sh --device cuda
```

按 Ctrl+B，再按 D 可離開畫面；`tmux attach -t eai-lab2` 可回到訓練工作階段。訓練使用 GPU 0；改成 `CUDA_VISIBLE_DEVICES=1` 可使用實體 GPU 1，目前一次只用一張 GPU。

若要先測試較短流程，可在正式訓練前使用：

```bash
CUDA_VISIBLE_DEVICES=0 bash run_training.sh --device cuda --epochs 1 --finetune-epochs 1
```

這仍會讀取完整資料集並執行 λ 實驗，且產生的模型準確率不代表正式訓練結果。之後執行預設命令會重新從頭訓練並更新同名權重；目前這個腳本沒有斷點續訓功能。

## 3. 如果希望使用 Jupyter

這不是執行 shell 流程的必要步驟。若偏好互動操作：

```bash
source .venv-train/bin/activate
python -m ipykernel install --user --name eai-lab2 --display-name 'EAI Lab2'
python prepare_server.py --device cuda
jupyter lab --no-browser --ip=127.0.0.1 --port=8888
```

在自己的電腦建立 SSH tunnel：

```bash
ssh -N -L 8888:127.0.0.1:8888 USER@SERVER
```

用瀏覽器開啟 Jupyter 印出的 localhost URL，依序開啟 `server_notebooks/` 的三份 notebook 並選擇 `EAI Lab2` kernel。不要直接對保留 Colab 設定的根目錄原始 notebooks 執行 Run All。

## 4. 匯出 ONNX 並驗證推論

確認 `checkpoints/model_prune_finetune.pth` 已產生後，在 repo 根目錄執行：

```bash
deactivate
python3 -m venv .venv-export
source .venv-export/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-export.txt
python -m pip check

python export_onnx.py --checkpoint checkpoints/model_prune_finetune.pth
python infer.py
python infer.py /path/to/test.png --runs 100
```

最後一個命令需要自己提供圖片；不要照抄 `/path/to/test.png`。`infer.py` 固定以 CPU 執行，即使 server 有 GPU。成功後 `artifacts/model.onnx` 與 `artifacts/reference.npz` 可一起發佈供 edge device 使用，詳見 [DEPLOYMENT.md](DEPLOYMENT.md)。

## 官方參考

- [PyTorch 歷史版本安裝指令](https://pytorch.org/get-started/previous-versions/)
- [cu118 PyTorch wheel 清單](https://download.pytorch.org/whl/cu118/torch/)
- [cu118 torchvision wheel 清單](https://download.pytorch.org/whl/cu118/torchvision/)
- [NVIDIA CUDA 相容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
- [Jupyter 安裝](https://jupyter.org/install)
