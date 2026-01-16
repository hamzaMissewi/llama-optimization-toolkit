# LLM Fine-Tuning & Optimization Workspace

This project is dedicated to mastering LLM fine-tuning, specifically focusing on **Llama 3.1 8B**.

## 🚀 Key Features

- **Optimized Training**: Uses [Unsloth](https://github.com/unslothai/unsloth) for 2x faster training and 70% less VRAM usage.
- **Quantization**: Implements 4-bit (QLoRA) for efficient fine-tuning on consumer hardware.
- **Multi-Format Support**: Export to LoRA, Merged 16-bit, or GGUF (for Ollama/Llama.cpp).
- **Pro Inference**: Scripts for high-performance inference.

## 📁 File Structure

- `fine_tuning_masterclass.ipynb`: The primary notebook for training. Follow this for a complete walkthrough.
- `dd.ipynb`: Optimized inference script (previously for model loading).
- `data_prep.py`: Utility script to clean and format your own datasets.
- `about.md`: Contextual guide on RAG vs. Fine-tuning.

## 🛠 Prerequisites

- **GPU**: NVIDIA GPU (8GB+ VRAM recommended, 16GB+ for best results).
- **Python**: 3.10+
- **Environment**: CUDA 12.1+ (recommended for Unsloth).

## 🎓 Workflow

1. **Prepare Data**: Use `data_prep.py` to convert your raw data (CSV/JSON/Text) into Instruction-Input-Output format.
2. **Fine-Tune**: Open `fine_tuning_masterclass.ipynb` and run the steps to train your model.
3. **Optimize**: Export the model to GGUF using the export cell in the notebook.
4. **Deploy**: Use the fine-tuned model in `dd.ipynb` for inference.

---

_Created with ❤️ by Antigravity AI_
