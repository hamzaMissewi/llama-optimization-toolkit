"""
🚀 Model Export and Deployment Utilities

This module provides comprehensive tools for exporting and deploying fine-tuned models:
- Multiple export formats (GGUF, ONNX, TensorRT)
- Model merging and optimization
- Deployment scripts for different platforms
- API server setup
- Docker containerization

Supported Export Formats:
- GGUF (for Ollama/Llama.cpp)
- ONNX (for web/mobile deployment)
- Merged model (full model with LoRA merged)
- Quantized versions
"""

import torch
import os
import json
import shutil
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import subprocess
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import gc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelExporter:
    """Comprehensive model export and deployment toolkit"""
    
    def __init__(self, model_path: str, tokenizer_path: Optional[str] = None):
        """
        Initialize exporter with a model
        
        Args:
            model_path: Path to the fine-tuned model
            tokenizer_path: Path to tokenizer (defaults to model_path)
        """
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model and tokenizer
        self._load_model()
    
    def _load_model(self):
        """Load model and tokenizer"""
        logger.info(f"Loading model: {self.model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path,
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        logger.info("✅ Model loaded successfully")
    
    def merge_lora_weights(self, base_model_path: str, output_path: str) -> str:
        """
        Merge LoRA weights with base model
        
        Args:
            base_model_path: Path to the base model
            output_path: Path to save merged model
        
        Returns:
            Path to merged model
        """
        logger.info(f"Merging LoRA weights from {self.model_path} with {base_model_path}")
        
        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        # Load LoRA model
        lora_model = PeftModel.from_pretrained(base_model, self.model_path)
        
        # Merge weights
        merged_model = lora_model.merge_and_unload()
        
        # Save merged model
        merged_model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        
        # Save metadata
        metadata = {
            "base_model": base_model_path,
            "lora_adapter": self.model_path,
            "merged_at": str(torch.datetime.now()),
            "model_type": "merged"
        }
        
        with open(os.path.join(output_path, "merge_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"✅ Merged model saved to {output_path}")
        
        # Clean up memory
        del base_model, lora_model, merged_model
        gc.collect()
        torch.cuda.empty_cache()
        
        return output_path
    
    def export_to_gguf(self, output_path: str, quantization: str = "q4_0") -> str:
        """
        Export model to GGUF format for use with Ollama/Llama.cpp
        
        Args:
            output_path: Path to save GGUF file
            quantization: Quantization level (q4_0, q4_1, q5_0, q5_1, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k, q8_k)
        
        Returns:
            Path to GGUF file
        """
        logger.info(f"Exporting to GGUF format with quantization: {quantization}")
        
        # First convert to fp16 if needed
        temp_path = output_path.replace(".gguf", "_temp")
        self.model.save_pretrained(temp_path, safe_serialization=True)
        self.tokenizer.save_pretrained(temp_path)
        
        # Use llama.cpp to convert to GGUF
        try:
            # Check if llama.cpp is available
            result = subprocess.run(["convert", "--help"], capture_output=True, text=True)
            if result.returncode != 0:
                raise FileNotFoundError("llama.cpp convert tool not found")
            
            # Convert to GGUF
            cmd = [
                "convert",
                "--model", temp_path,
                "--outfile", output_path,
                "--outtype", quantization
            ]
            
            subprocess.run(cmd, check=True)
            
            logger.info(f"✅ GGUF model saved to {output_path}")
            
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            logger.warning(f"llama.cpp not available: {e}")
            logger.info("Please install llama.cpp and ensure 'convert' tool is in PATH")
            logger.info("Alternative: Use Ollama with: ollama create mymodel -f Modelfile")
            
            # Create Modelfile for Ollama
            self._create_ollama_modelfile(output_path.replace(".gguf", "_Modelfile"))
        
        # Clean up temp files
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)
        
        return output_path
    
    def _create_ollama_modelfile(self, modelfile_path: str):
        """Create Ollama Modelfile"""
        modelfile_content = f"""FROM {self.model_path}

TEMPLATE \"\"\"<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
\"\"\"

PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
"""
        
        with open(modelfile_path, "w") as f:
            f.write(modelfile_content)
        
        logger.info(f"📝 Ollama Modelfile created: {modelfile_path}")
        logger.info("Use with: ollama create mymodel -f " + modelfile_path)
    
    def export_to_onnx(self, output_path: str, opset_version: int = 14) -> str:
        """
        Export model to ONNX format for web/mobile deployment
        
        Args:
            output_path: Path to save ONNX model
            opset_version: ONNX opset version
        
        Returns:
            Path to ONNX model
        """
        logger.info(f"Exporting to ONNX format (opset {opset_version})")
        
        try:
            import onnx
            import onnxruntime as ort
            from transformers.onnx import export
        except ImportError:
            logger.error("Please install onnx and onnxruntime: pip install onnx onnxruntime")
            raise
        
        # Export to ONNX
        onnx_path = output_path if output_path.endswith('.onnx') else output_path + '.onnx'
        
        # Create dummy input
        dummy_input = torch.randint(0, self.tokenizer.vocab_size, (1, 128))
        
        # Export model
        torch.onnx.export(
            self.model,
            dummy_input,
            onnx_path,
            input_names=['input_ids'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch_size', 1: 'sequence_length'},
                'logits': {0: 'batch_size', 1: 'sequence_length'}
            },
            opset_version=opset_version
        )
        
        # Verify ONNX model
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        
        logger.info(f"✅ ONNX model saved to {onnx_path}")
        return onnx_path
    
    def create_api_server(self, output_dir: str, port: int = 8000) -> str:
        """
        Create FastAPI server for model deployment
        
        Args:
            output_dir: Directory to save server files
            port: Port for the API server
        
        Returns:
            Path to server directory
        """
        logger.info(f"Creating API server in {output_dir}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Create requirements.txt
        requirements = """fastapi==0.104.1
uvicorn==0.24.0
transformers==4.36.0
torch==2.1.0
pydantic==2.5.0
python-multipart==0.0.6
"""
        
        with open(os.path.join(output_dir, "requirements.txt"), "w") as f:
            f.write(requirements)
        
        # Create main.py
        server_code = '''from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import uvicorn

app = FastAPI(title="Custom LLM API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and tokenizer
model_path = "MODEL_PATH_PLACEHOLDER"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)

class GenerationRequest(BaseModel):
    prompt: str
    max_length: int = 200
    temperature: float = 0.7
    top_p: float = 0.9

class GenerationResponse(BaseModel):
    response: str
    model: str

@app.get("/")
async def root():
    return {"message": "Custom LLM API is running"}

@app.post("/generate", response_model=GenerationResponse)
async def generate_text(request: GenerationRequest):
    try:
        # Tokenize input
        inputs = tokenizer(request.prompt, return_tensors="pt").to(model.device)
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_length,
                do_sample=True,
                temperature=request.temperature,
                top_p=request.top_p,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode response
        response = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[-1]:],
            skip_special_tokens=True
        )
        
        return GenerationResponse(
            response=response,
            model=model_path
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
        
        # Replace placeholder with actual model path
        server_code = server_code.replace("MODEL_PATH_PLACEHOLDER", self.model_path)
        
        with open(os.path.join(output_dir, "main.py"), "w") as f:
            f.write(server_code)
        
        # Create Dockerfile
        dockerfile = '''FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    git \\
    wget \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
'''
        
        with open(os.path.join(output_dir, "Dockerfile"), "w") as f:
            f.write(dockerfile)
        
        # Create README
        readme = f"""# Custom LLM API Server

## Quick Start

### Local Development
```bash
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port {port}
```

### Docker Deployment
```bash
docker build -t custom-llm-api .
docker run -p {port}:{port} custom-llm-api
```

## API Usage

### Generate Text
```bash
curl -X POST "http://localhost:{port}/generate" \\
     -H "Content-Type: application/json" \\
     -d '{{
       "prompt": "What is machine learning?",
       "max_length": 100,
       "temperature": 0.7
     }}'
```

## Model Information
- Model Path: {self.model_path}
- API Version: 1.0.0
"""
        
        with open(os.path.join(output_dir, "README.md"), "w") as f:
            f.write(readme)
        
        logger.info(f"✅ API server created in {output_dir}")
        return output_dir
    
    def create_deployment_package(self, output_dir: str, formats: List[str] = None) -> str:
        """
        Create complete deployment package with multiple formats
        
        Args:
            output_dir: Directory to save deployment package
            formats: List of formats to export (gguf, onnx, api, merged)
        
        Returns:
            Path to deployment package
        """
        if formats is None:
            formats = ["api", "gguf"]
        
        logger.info(f"Creating deployment package with formats: {formats}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Copy original model
        model_copy_dir = os.path.join(output_dir, "original_model")
        shutil.copytree(self.model_path, model_copy_dir, dirs_exist_ok=True)
        
        # Export requested formats
        for format_type in formats:
            try:
                if format_type == "api":
                    api_dir = os.path.join(output_dir, "api_server")
                    self.create_api_server(api_dir)
                
                elif format_type == "gguf":
                    gguf_path = os.path.join(output_dir, "model.gguf")
                    self.export_to_gguf(gguf_path)
                
                elif format_type == "onnx":
                    onnx_path = os.path.join(output_dir, "model.onnx")
                    self.export_to_onnx(onnx_path)
                
                elif format_type == "merged":
                    # This requires base model path
                    logger.warning("Merged format requires base model path. Skipping.")
                
            except Exception as e:
                logger.error(f"Failed to export {format_type}: {e}")
        
        # Create deployment guide
        guide = f"""# Model Deployment Guide

This package contains your fine-tuned model in multiple formats ready for deployment.

## Contents
- `original_model/`: Original fine-tuned model (HuggingFace format)
"""
        
        if "api" in formats:
            guide += "- `api_server/`: FastAPI server for REST API deployment\n"
        
        if "gguf" in formats:
            guide += "- `model.gguf`: GGUF format for Ollama/Llama.cpp\n"
        
        if "onnx" in formats:
            guide += "- `model.onnx`: ONNX format for web/mobile deployment\n"
        
        guide += f"""
## Quick Deployment Options

### 1. API Server (Recommended for web applications)
```bash
cd api_server
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 2. Ollama (For local CLI use)
```bash
ollama create mymodel -f api_server/Modelfile
ollama run mymodel
```

### 3. Docker (For production)
```bash
cd api_server
docker build -t custom-llm-api .
docker run -p 8000:8000 custom-llm-api
```

## Model Information
- Original Path: {self.model_path}
- Export Date: {torch.datetime.now()}
- Formats: {', '.join(formats)}
"""
        
        with open(os.path.join(output_dir, "DEPLOYMENT.md"), "w") as f:
            f.write(guide)
        
        logger.info(f"✅ Deployment package created: {output_dir}")
        return output_dir


def main():
    """Example usage"""
    print("🚀 Model Export Utilities Ready!")
    print("\nExample usage:")
    print("1. exporter = ModelExporter('path/to/model')")
    print("2. exporter.create_api_server('api_server')")
    print("3. exporter.export_to_gguf('model.gguf')")
    print("4. exporter.create_deployment_package('deployment', ['api', 'gguf'])")


if __name__ == "__main__":
    main()
