# Lab 2：ONNX 硬體／Server 部署

本流程使用專案自訂的剪枝 ResNet50（CIFAR-10，10 類），在開發電腦匯出 FP32 ONNX，再以 ONNX Runtime 在 server 或 Raspberry Pi CPU 上推論。不需要重新訓練，也不需要更動既有 notebook。

**若沒有保留訓練權重，需要從頭訓練，請先依 [SERVER_SETUP.md](SERVER_SETUP.md) 建置 GPU 訓練環境並執行三階段流程。**

建議先用 x86-64 Linux server 或 Raspberry Pi 5＋64 位元 Raspberry Pi OS 驗證。以下 Linux 指令也適用於 server。建議 Python 3.11／3.12，套件必須有對應作業系統、Python 版本及 CPU 架構的 wheel。

## 1. 開發電腦：準備訓練好的權重

使用 `train_prune_model.ipynb` 產生的 `model_prune_finetune.pth`，其中必須包含 `cfg` 與 `state_dict`。剪枝後的模型必須依 `cfg` 重建；請勿換成 torchvision 的預設 ResNet50。

repo 目前沒有訓練權重。請從完成訓練的環境（例如 Google Drive）下載 checkpoint，再提供其路徑。這套部署工具不會自動訓練或下載模型。

在原本已安裝 PyTorch 的開發環境，於 repo 根目錄執行：

```powershell
python -m pip install -r requirements-export.txt
python export_onnx.py --checkpoint "C:\path\to\model_prune_finetune.pth"
```

Linux 開發環境同樣可執行：

```bash
python -m pip install -r requirements-export.txt
python export_onnx.py --checkpoint /path/to/model_prune_finetune.pth
```

預設產生：

```text
artifacts/
  model.onnx       # 單一模型檔，固定輸入 float32 [1, 3, 32, 32]
  reference.npz    # 合成輸入與 PyTorch 參考 logits [1, 10]
```

匯出工具會檢查 ONNX 結構，並以 `rtol=1e-3, atol=1e-4` 比對 PyTorch 與 ONNX Runtime 的輸出；通過後才寫入參考資料。參考資料用於數值一致性檢查，不能代表模型準確率。每次更換模型都應重新產生並一起更新兩個檔案。

可用 `--output-dir /path/to/artifacts` 改變輸出目錄。

## 2. 將部署程式與模型推上 GitHub

`.gitignore` 會排除虛擬環境、CIFAR-10 下載資料及 `.pth`／`.pt` 訓練權重，**不會排除 `artifacts/` 中的部署模型與參考資料**。因此匯出完成後，可以把部署需要的檔案一起 push，server clone 後不必再做轉換。

先檢查自己的變更，再加入部署檔案：

```bash
git status --short
git add .gitignore export_onnx.py infer.py models/resnet.py requirements.txt requirements-export.txt DEPLOYMENT.md artifacts/
git commit -m "Add ONNX export and CPU deployment workflow"
git push
```

以上命令只列出部署相關檔案；既有 notebook、報告等變更請依需求另外加入。若尚未匯出，push 的 repo 只會有程式與說明，server 仍須取得 `model.onnx` 與 `reference.npz` 才能驗證。

若模型單檔達到 GitHub 一般 Git 的 100 MiB 限制，改用 Git LFS 或 GitHub Release 分發，不要直接加入一般 Git。選擇 LFS 時，server 也必須安裝 Git LFS 並執行 `git lfs pull`。Release 方式則需下載模型與參考資料到 `artifacts/`。

## 3. Server／Raspberry Pi：下載並建立環境

將下面的 URL 與資料夾名稱換成自己的值：

```bash
git clone https://github.com/YOUR_ACCOUNT/YOUR_REPO.git
cd YOUR_REPO

# Debian / Ubuntu / Raspberry Pi OS；若已有 venv 可略過安裝。
sudo apt update
sudo apt install -y python3-venv

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Raspberry Pi 的 `uname -m` 應顯示 `aarch64`；x86-64 server 則通常為 `x86_64`。若安裝出現 `No matching distribution found`，先確認 Python 版本與系統架構是否有官方 wheel。

推論環境只需 ONNX Runtime、NumPy 和 Pillow，不需安裝 PyTorch、CUDA 或 Jupyter。

## 4. 驗證與圖片推論

先比對開發電腦保存的參考輸出：

```bash
python infer.py
```

成功會顯示 `PASS: device outputs match the PyTorch reference.`。找不到檔案時，確認 repo 是否已包含 `artifacts/model.onnx` 與 `artifacts/reference.npz`。

再使用一張實際圖片：

```bash
python infer.py /path/to/test.png
```

`test.png` 是使用者提供的圖片，不是 repo 內建檔案。建議先從 CIFAR-10 測試集選擇有標籤的 32×32 PNG。一般相機照片會縮放為 32×32，且與 CIFAR-10 可能有資料分布差異，不能用單張照片判定模型準確率。

前處理與 notebook 測試階段一致：RGB、float32、除以 255、mean `(0.4914, 0.4822, 0.4465)`、std `(0.2023, 0.1994, 0.2010)`、NCHW。非 32×32 圖片另外使用雙線性縮放，不做訓練用的隨機裁切或翻轉。

類別順序為 `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`。模型輸出為 logits，腳本使用 argmax 分類，未將 logits 當成機率。

暖機後重複推論 100 次，觀察平均與 P95：

```bash
python infer.py /path/to/test.png --runs 100 --threads 4
```

這是同一張圖片的推論時間，排除模型載入、圖片讀取與前處理；不代表完整服務回應時間。預設暖機 3 次，可以透過 `--warmup` 調整。CPU 執行緒數預設 4，請依硬體調整。

自訂模型與參考資料位置：

```bash
python infer.py --model /path/to/model.onnx --reference /path/to/reference.npz
```

後續更新 repo：

```bash
git pull
source .venv/bin/activate
python -m pip install -r requirements.txt
python infer.py
```

## 5. 驗收與後續最佳化

1. ONNX 匯出及開發電腦數值比對通過。
2. 實際 server／硬體的參考輸出比對通過。
3. 使用同一批有標籤的 CIFAR-10 測試圖片，比較準確率。
4. 記錄硬體型號、OS、Python／套件版本、執行緒數及暖機後延遲。

目前先使用 FP32 CPU 推論。若硬體速度未達需求，再考慮 INT8 量化；若使用 Jetson Orin Nano 且希望利用 GPU，再評估 TensorRT。`infer.py` 明確使用 `CPUExecutionProvider`，不會自動使用 GPU 或 NPU。

套件清單採相容版本範圍，並非完整鎖版。完成目標硬體驗證後，可用 `python -m pip freeze > requirements-server.lock.txt` 保存該環境的確切版本。

## 官方參考

- [PyTorch 2.9 ONNX 匯出](https://docs.pytorch.org/docs/2.9/onnx.html)
- [ONNX Runtime Python 與平台支援](https://onnxruntime.ai/docs/get-started/with-python)
- [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)
- [GitHub 大型檔案限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
