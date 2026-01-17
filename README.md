# 🚀 Llama Optimization Toolkit - Complete LLM Fine-Tuning Suite

A comprehensive toolkit for fine-tuning, optimizing, and deploying open-source LLMs. Perfect for beginners and advanced users who want to train custom language models efficiently.

## ✨ Key Features

- **🤖 Smart Model Selection**: Automatic model recommendation based on your hardware
- **📊 Advanced Data Preparation**: Convert CSV/JSON to training-ready formats
- **⚡ Efficient Fine-Tuning**: LoRA/QLoRA for memory-efficient training
- **📈 Comprehensive Evaluation**: Built-in metrics and quality assessment
- **🚀 Easy Deployment**: Export to GGUF, ONNX, or API server
- **🎯 Beginner-Friendly**: Step-by-step notebooks and utilities

## 🎯 Perfect For

- **Beginners**: Learn LLM fine-tuning with guided notebooks
- **Developers**: Integrate custom models into applications
- **Researchers**: Experiment with different architectures
- **Businesses**: Create domain-specific models
- **Students**: Understand modern LLM training techniques

## 📁 Project Structure

### 📓 Notebooks (Start Here)

- **`custom-llm-finetuning.ipynb`** - 🌟 **Main training notebook** - Complete step-by-step fine-tuning guide
- **`chat-llama.ipynb`** - Optimized Llama inference with quantization
- **`complete-LLM-rag-setup.ipynb`** - Complete RAG system implementation

### 🛠️ Utilities & Tools

- **`model_selector.py`** - 🤖 Smart model selection based on your hardware
- **`data_preparation.py`** - 📊 Advanced data preparation and cleaning
- **`evaluation.py`** - 📈 Model evaluation and metrics
- **`model_export.py`** - 🚀 Model export and deployment tools

### 🎯 Inference Scripts

- **`basic-llm-setup-hugging-face.py`** - Simple HuggingFace model wrapper
- **`quantized-llm-for-low-memory.py`** - Memory-efficient quantized inference
- **`basic-rag-system-with-chromadb.py`** - Basic RAG with ChromaDB
- **`advanced-rag-langchain-faiss.py`** - Advanced RAG with LangChain + FAISS
- **`pdf-rag-system.py`** - PDF-based RAG system

## 🚀 Quick Start (5 Minutes)

### 1. Install Dependencies

```bash
pip install transformers torch datasets accelerate peft bitsandbytes
pip install pandas matplotlib seaborn
```

### 2. Choose Your Model

```python
from model_selector import ModelSelector
selector = ModelSelector()
selector.print_model_recommendations("beginners")  # See what works for your hardware
```

### 3. Prepare Your Data

```python
from data_preparation import DataPreparator
preparator = DataPreparator()
preparator.csv_to_alpaca("your_data.csv", "training_data.json",
                        "instruction_col", "input_col", "output_col")
```

### 4. Start Training

Open **`custom-llm-finetuning.ipynb`** and run the cells step-by-step!

## 📋 Supported Models

### 🌱 Beginner Models (2-4GB VRAM)

- **TinyLlama-1.1B** - Fastest training, great for learning
- **Gemma-2B** - Google's efficient model
- **Phi-2** - Excellent for coding tasks

### 🚀 Intermediate Models (6-8GB VRAM)

- **Llama-3.2-3B** - Modern architecture
- **Phi-3-Mini** - Advanced reasoning
- **Qwen2-1.5B** - Multilingual support

### 💪 Advanced Models (12GB+ VRAM)

- **Llama-3.1-8B** - State-of-the-art
- **Mistral-7B** - High quality
- **Qwen2-7B** - Powerful multilingual

## 🎓 Complete Training Workflow

### Step 1: Hardware Assessment

```python
from model_selector import ModelSelector
selector = ModelSelector()
selector.print_hardware_info()  # See your specs
```

### Step 2: Model Selection

```python
models = selector.get_recommended_models("your_use_case")
config = selector.get_optimal_config(models[0].name)
```

### Step 3: Data Preparation

```python
# Convert CSV to training format
preparator.csv_to_alpaca("data.csv", "train.json", "prompt", "context", "answer")

# Split dataset
train, val, test = preparator.split_dataset("train.json")

# Analyze quality
stats = preparator.analyze_dataset("train.json")
```

### Step 4: Training (Notebook)

Open **`custom-llm-finetuning.ipynb`** and follow the guided training process.

### Step 5: Evaluation

```python
from evaluation import ModelEvaluator
evaluator = ModelEvaluator("path/to/your/model")
result = evaluator.run_comprehensive_evaluation("test_data.json")
print(f"Model Quality Score: {result.metrics}")
```

### Step 6: Deployment

```python
from model_export import ModelExporter
exporter = ModelExporter("path/to/your/model")

# Create API server
exporter.create_api_server("my_api_server")

# Export for Ollama
exporter.export_to_gguf("model.gguf")

# Complete deployment package
exporter.create_deployment_package("deployment", ["api", "gguf"])
```

## 🛠 System Requirements

### Minimum Requirements

- **Python**: 3.10+
- **RAM**: 8GB+
- **Storage**: 10GB+ free space

### Recommended for Best Experience

- **GPU**: NVIDIA GPU (8GB+ VRAM recommended, 16GB+ for best results)
- **CUDA**: 12.1+ (for optimal performance)
- **RAM**: 16GB+

### Cloud Options

- **Google Colab**: Free tier works with small models
- **Kaggle**: Free GPU notebooks
- **AWS/GCP/Azure**: Choose instances with GPU support

## 📚 Learning Resources

### 🎓 Beginner Tutorials

1. **Start Here**: Open `custom-llm-finetuning.ipynb`
2. **Model Selection**: Run `model_selector.py` to find your perfect model
3. **Data Prep**: Use `data_preparation.py` to format your data

### 📖 Advanced Topics

- **LoRA vs QLoRA**: Understanding parameter-efficient fine-tuning
- **Quantization**: 4-bit vs 8-bit trade-offs
- **Evaluation Metrics**: Beyond perplexity
- **Deployment**: Production-ready setups

## 🔧 Common Use Cases

### 📝 Chatbot Training

```python
# Use conversational data format
data = [
    {
        "instruction": "How do I reset my password?",
        "input": "",
        "output": "To reset your password, click on 'Forgot Password'..."
    }
]
```

### 💻 Code Assistant

```python
# Use code examples
selector.print_model_recommendations("coding")  # Phi-2 recommended
```

### 🌍 Multilingual Support

```python
# For non-English tasks
selector.print_model_recommendations("multilingual")  # Qwen2 recommended
```

## 🚀 Deployment Options

### 1. Local API Server

```bash
cd my_api_server
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 2. Ollama Integration

```bash
ollama create mymodel -f Modelfile
ollama run mymodel
```

### 3. Docker Deployment

```bash
docker build -t custom-llm-api .
docker run -p 8000:8000 custom-llm-api
```

### 4. Cloud Deployment

- **HuggingFace Spaces**: Easy web interface
- **AWS SageMaker**: Production-ready
- **Google Cloud AI Platform**: Scalable deployment

## 🤝 Contributing

We welcome contributions! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **HuggingFace** for the transformers library
- **PEFT** for parameter-efficient fine-tuning
- **BitsAndBytes** for quantization
- The open-source AI community

## 📞 Support

- **Issues**: Report bugs on GitHub
- **Discussions**: Ask questions and share ideas
- **Documentation**: Check inline comments and docstrings

---

_🚀 Created with ❤️ by the AI community for democratizing LLM fine-tuning_

**⭐ If this helped you, please give us a star on GitHub!**
