# 🚀 MLX-LLM-Finetune

[![MLX](https://img.shields.io/badge/MLX-Apple_Silicon-black?logo=apple&style=for-the-badge)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-Qwen_2.5-blue?style=for-the-badge)](https://huggingface.co/Qwen)
[![License](https://img.shields.io/badge/License-Non--Commercial-red?style=for-the-badge)]()

[English](#english) | [日本語](#japanese)

---

<a name="english"></a>
## 🇬🇧 English

### 📖 Introduction
A streamlined, high-efficiency framework for **fine-tuning Large Language Models (LLMs)** on Apple Silicon using [MLX](https://github.com/ml-explore/mlx).

This project is optimized for **Qwen 2.5** (7B/14B/32B) but is compatible with other MLX-supported models. It features a simplified **3-step workflow** to take you from raw data to a custom-trained chat model.

### ✨ Key Features
*   **Apple Silicon Optimized**: Built on MLX for lightning-fast training on M1/M2/M3 /M4 chips.
*   **3-Step Workflow**: Clear pipeline: `Prepare -> Train -> Test`.
*   **AnyDoor Gateway**: A unified testing script (`test_chat_gateway.py`) to instantly switch between different LoRA adapters.
*   **Flexible Data Handling**: Supports both raw text (monologue) and QA pair datasets.
*   **Auto-Logging**: Training adapters are automatically timestamped and organized.

### 🛠️ Installation

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/nRyan7/MLX-LLM-Finetune.git
    cd MLX-LLM-Finetune
    ```

2.  **Set up Environment (Conda recommended)**
    ```bash
    conda create -n mlx_env python=3.10 -y
    conda activate mlx_env
    pip install -r requirements.txt
    ```
    *(Note: Ensure you have `mlx`, `mlx-lm`, `transformers` installed)*

### 🚀 Usage Guide

#### Step 1: Prepare Data 📦
Split your raw `.jsonl` data into training and validation sets automatically.
```bash
# For raw text data
python step1_split_text_data.py

# For QA/Dialogue data
python step1_split_qa_data.py
```
*Output: `./mlx_data_text/` or `./mlx_data_qa/`*

#### Step 2: Fine-tune (LoRA) 🔥
Run the optimized shell script to start training.
```bash
# Train on Text Data
./run_mlx_train_32b_text.sh

# Train on QA Data
./run_mlx_train_32b_qa.sh
```
*Output: `adapters_32b_text_YYYYMMDD_HHMMSS.npz`*

#### Step 3: Test (AnyDoor) 🚪
Use the "AnyDoor" gateway to chat with your model.
1. Open `test_chat_gateway.py`.
2. Edit the `TARGET_LORA` variable at the top to point to your new adapter file.
3. Run:
```bash
python test_chat_gateway.py
```

---

<a name="japanese"></a>
## 🇯🇵 日本語

### 📖 はじめに
Apple Silicon (M1/M2/M3/M4) 搭載の Mac で、[MLX](https://github.com/ml-explore/mlx) フレームワークを使用して **大規模言語モデル (LLM) を効率的に微調整（ファインチューニング）** するためのプロジェクトです。

**Qwen 2.5** (7B/14B/32B) に最適化されていますが、他の MLX 対応モデルでも使用可能です。データ準備から対話テストまでを **シンプルな3ステップ** で完了できるように設計されています。

### ✨ 主な特徴
*   **Apple Silicon 最適化**: MLX をコアに使用し、Mac 上で驚異的なトレーニング速度を実現。
*   **3ステップ・ワークフロー**: `準備 -> 学習 -> テスト` の明確なパイプライン。
*   **AnyDoor (どこでもドア) ゲートウェイ**: `test_chat_gateway.py` を使うことで、異なる LoRA アダプターを瞬時に切り替えてテスト可能。
*   **柔軟なデータ処理**: 生テキスト（モノローグ）と QA（対話）データの両方に対応。
*   **自動管理**: 学習済みのアダプターファイルには自動的にタイムスタンプが付与され、整理されます。

### 🛠️ インストール

1.  **リポジトリのクローン**
    ```bash
    git clone https://github.com/nRyan7/MLX-LLM-Finetune.git
    cd MLX-LLM-Finetune
    ```

2.  **環境設定 (Conda 推奨)**
    ```bash
    conda create -n mlx_env python=3.10 -y
    conda activate mlx_env
    pip install -r requirements.txt
    ```
    *(注意: `mlx`, `mlx-lm`, `transformers` がインストールされていることを確認してください)*

### 🚀 使い方

#### Step 1: データ準備 📦
生の `.jsonl` データをトレーニング用と検証用に自動分割します。
```bash
# テキストデータの場合
python step1_split_text_data.py

# QA/対話データの場合
python step1_split_qa_data.py
```
*出力先: `./mlx_data_text/` または `./mlx_data_qa/`*

#### Step 2: ファインチューニング (LoRA) 🔥
最適化されたシェルスクリプトを実行してトレーニングを開始します。
```bash
# テキストデータで学習
./run_mlx_train_32b_text.sh

# QAデータで学習
./run_mlx_train_32b_qa.sh
```
*出力ファイル: `adapters_32b_text_YYYYMMDD_HHMMSS.npz`*

#### Step 3: テスト (AnyDoor) 🚪
"AnyDoor" ゲートウェイを使用してモデルと会話します。
1. `test_chat_gateway.py` を開きます。
2. ファイル上部の `TARGET_LORA` 変数を使用したいアダプターファイル名に変更します。
3. 実行します：
```bash
python test_chat_gateway.py
```

---

## 📜 License & Copyright / ライセンスと著作権

**Copyright (c) 2025 Ryan**

### 🇬🇧 English
This project is open-sourced for **educational and learning purposes only**.

*   ✅ **Allowed**: Personal study, research, and non-commercial usage.
*   🚫 **Prohibited**: Any form of commercial use without explicit permission.

For commercial inquiries, please contact: **ranrinhk@gmail.com**

### 🇯🇵 日本語
本プロジェクトは**学習および教育目的**でのみ公開されています。

*   ✅ **許可**: 個人の学習、研究、非商用利用。
*   🚫 **禁止**: 許可のない商用利用は固く禁じられています。

商用利用に関するお問い合わせは、下記までご連絡ください：
📧 **ranrinhk@gmail.com**

---
Happy Fine-tuning! 🚀
