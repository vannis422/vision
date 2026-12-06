# Vision｜以 PyTorch 實作影像分類

本專案記錄以 Python 與 PyTorch 學習深度學習影像分類的實作過程，涵蓋 MNIST 手寫數字辨識與 CIFAR-10 彩色影像分類。透過多層感知器（MLP）、卷積神經網路（CNN）與循環神經網路（RNN），練習資料前處理、模型建構、訓練、驗證及結果分析。

專案以 Jupyter Notebook 呈現，保留程式註解、資料觀察及訓練輸出，適合作為深度學習入門的學習紀錄。內容使用一般影像資料集，尚未涉及醫療影像或臨床資料。

## 專案內容

| Notebook | 資料集 | 模型 | 實作重點 |
| --- | --- | --- | --- |
| [MLP.ipynb](MLP.ipynb) | MNIST | MLP | 影像展平、全連接網路、資料切分與測試準確率 |
| [CNN.ipynb](CNN.ipynb) | MNIST | CNN | 卷積、池化及訓練／評估損失曲線 |
| [cifar10.ipynb](cifar10.ipynb) | CIFAR-10 | CNN、RNN | 原始資料轉換、自訂 Dataset、ImageFolder、正規化與模型實驗 |

## 學習目標

- 理解影像從 PIL、NumPy 陣列轉換成 PyTorch Tensor 的流程與維度變化。
- 使用 Dataset 與 DataLoader 建立批次資料載入流程。
- 透過 `nn.Module` 定義模型，理解前向傳遞、損失計算、反向傳遞與參數更新。
- 正確切換 `model.train()` 與 `model.eval()`，並在評估階段使用 `torch.no_grad()`。
- 觀察訓練與驗證損失，練習辨識過度擬合及評估流程中的限制。

## 資料集與前處理

### MNIST

- 28 × 28 單通道灰階影像，共 10 個數字類別。
- 官方訓練集 60,000 筆，測試集 10,000 筆。
- 使用 `torchvision.datasets.MNIST` 自動下載至 `./data`。
- 目前啟用的前處理為 `ToTensor()`，將像素值轉換至 `[0, 1]`。
- MLP 將影像展平成 784 維向量；CNN 保留影像的空間維度。

### CIFAR-10

- 32 × 32 RGB 彩色影像，共 10 個類別：airplane、automobile、bird、cat、deer、dog、frog、horse、ship、truck。
- 原始訓練集 50,000 筆，測試集 10,000 筆。
- Notebook 下載原始 Python 格式資料，將各批次轉成 PNG，依類別存放在 `cifar10/train/` 與 `cifar10/test/`。
- 前處理使用 `ToTensor()` 及各通道 mean、std 均為 0.5 的 `Normalize()`，將像素值轉換至約 `[-1, 1]`。
- Notebook 包含自訂 `CIFAR10ImageFolder` 練習，後續實際訓練則使用 `torchvision.datasets.ImageFolder`。

## 模型與訓練設定

| 模型 | 架構摘要 | Batch size | Epochs |
| --- | --- | --- | --- |
| MNIST MLP | Flatten → 784 → 256 → 128 → 10；隱藏層使用 ReLU | 64 | 10 |
| MNIST CNN | Conv 1→32 → Conv 32→64 → MaxPool → Flatten → 128 → 10；卷積層與隱藏全連接層使用 ReLU | 64 | 10 |
| CIFAR-10 CNN | 三組 Conv + ReLU + MaxPool，通道數 32、64、128；接 2048→256→10 全連接層及 Dropout 0.5 | 128 | 10 |
| CIFAR-10 RNN | 輸入 reshape 為 32×96 → 單層 RNN（hidden size 128）→ 最後時間步 → 10 類輸出 | 128 | 10 |

各模型使用 Adam 最佳化器、學習率 `0.001` 與 `CrossEntropyLoss`。程式會在 CUDA 可用時使用 GPU，否則使用 CPU。

注意：CIFAR-10 RNN 直接將 `[B, 3, 32, 32]` reshape 為 `[B, 32, 96]`，沒有先調整通道順序，因此不應解讀為「逐列讀取 RGB 像素」。

## 快速開始

### 方法一：Google Colab

不需先在本機建立環境，可直接開啟以下 Notebook：

- [在 Colab 開啟 MLP.ipynb](https://colab.research.google.com/github/vannis422/vision/blob/main/MLP.ipynb)
- [在 Colab 開啟 CNN.ipynb](https://colab.research.google.com/github/vannis422/vision/blob/main/CNN.ipynb)
- [在 Colab 開啟 cifar10.ipynb](https://colab.research.google.com/github/vannis422/vision/blob/main/cifar10.ipynb)

可在執行階段設定中選擇 GPU。執行前先確認下方「重現注意事項」，再從第一個儲存格依序執行。首次執行需要網路下載資料；CIFAR-10 轉存大量 PNG 也需要時間與磁碟空間。

### 方法二：本機 Jupyter

先安裝 Python 與 Git，再取得專案：

```bash
git clone https://github.com/vannis422/vision.git
cd vision
python -m venv .venv
```

Windows PowerShell 啟用虛擬環境：

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS／Linux 啟用虛擬環境：

```bash
source .venv/bin/activate
```

安裝 Notebook 使用的套件並開啟 Jupyter：

```bash
python -m pip install torch torchvision numpy matplotlib scikit-learn Pillow jupyterlab
python -m jupyter lab
```

上述為基本安裝方式；GPU 環境請依作業系統與 CUDA 條件，使用 [PyTorch 官方安裝指引](https://pytorch.org/get-started/locally/) 選擇相容的 `torch`、`torchvision` 組合。本專案尚未提供鎖定版本的環境檔。
