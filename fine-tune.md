---
description: How to fine-tune Llama 3.1 8B in this workspace
---

# Fine-Tuning Workflow

Follow these steps to fine-tune your LLM effectively.

## 1. Environment Setup

// turbo

1. Install dependencies:
   ```powershell
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
   pip install --no-deps packaging ninja einops flash-attn xformers trl peft accelerate bitsandbytes
   ```

## 2. Prepare Your Dataset

1. Place your raw data (CSV) in the project root.
2. Use `data_prep.py` to convert it:
   ```python
   from data_prep import csv_to_alpaca
   csv_to_alpaca("your_data.csv", "dataset.json", "instruction_col", "input_col", "output_col")
   ```

## 3. Run Fine-Tuning

1. Open `fine_tuning_masterclass.ipynb`.
2. Update the dataset path in the "Data Preparation" section to point to your `dataset.json`.
3. Run all cells to train.

## 4. Export & Test

1. Export to GGUF using the last cell in `fine_tuning_masterclass.ipynb`.
2. Use `dd.ipynb` to test the fine-tuned model (point it to your saved adapter path).
