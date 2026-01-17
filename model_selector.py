"""
🤖 Model Selection and Configuration Utility

This module helps users select appropriate models for fine-tuning based on:
- Available GPU memory
- Use case requirements
- Model performance characteristics
- Hardware constraints

Supported Models:
- TinyLlama series (1.1B - 3B)
- Microsoft Phi series (2B - 3.8B)
- Google Gemma series (2B - 7B)
- Meta Llama series (1B - 8B)
- Mistral series (7B)
"""

import torch
import psutil
import gc
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ModelInfo:
    """Information about a model"""
    name: str
    size: str  # in billions of parameters
    memory_gb: float  # approximate memory requirement
    description: str
    best_for: List[str]
    requires_auth: bool = False
    chat_model: bool = True
    code_model: bool = False
    multilingual: bool = False

class ModelSelector:
    """Intelligent model selection based on hardware and use case"""
    
    def __init__(self):
        self.models = self._initialize_models()
        self.hardware_info = self._get_hardware_info()
    
    def _initialize_models(self) -> Dict[str, ModelInfo]:
        """Initialize database of supported models"""
        return {
            # Tiny Models (Great for beginners, low memory)
            "tinyllama-1.1b": ModelInfo(
                name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                size="1.1B",
                memory_gb=2.5,
                description="Small, fast chat model perfect for learning",
                best_for=["beginners", "chat", "quick experiments", "low memory"],
                chat_model=True
            ),
            "gemma-2b": ModelInfo(
                name="google/gemma-2b-it",
                size="2B",
                memory_gb=4.0,
                description="Google's efficient instruction-tuned model",
                best_for=["general purpose", "instruction following", "balanced performance"],
                chat_model=True
            ),
            "phi-2": ModelInfo(
                name="microsoft/phi-2",
                size="2.7B",
                memory_gb=5.5,
                description="Microsoft's model excellent for coding and reasoning",
                best_for=["coding", "reasoning", "technical tasks"],
                code_model=True
            ),
            "phi-3-mini": ModelInfo(
                name="microsoft/Phi-3-mini-4k-instruct",
                size="3.8B",
                memory_gb=8.0,
                description="Advanced reasoning capabilities in compact size",
                best_for=["reasoning", "complex instructions", "advanced tasks"],
                chat_model=True
            ),
            
            # Medium Models (Good balance of performance and memory)
            "llama-3.2-1b": ModelInfo(
                name="meta-llama/Llama-3.2-1B-Instruct",
                size="1B",
                memory_gb=3.0,
                description="Latest Llama model with improved performance",
                best_for=["modern architecture", "instruction following", "balanced tasks"],
                chat_model=True
            ),
            "llama-3.2-3b": ModelInfo(
                name="meta-llama/Llama-3.2-3B-Instruct",
                size="3B",
                memory_gb=8.0,
                description="Larger Llama model for better performance",
                best_for=["better performance", "complex tasks", "production use"],
                chat_model=True
            ),
            "qwen2-1.5b": ModelInfo(
                name="Qwen/Qwen2-1.5B-Instruct",
                size="1.5B",
                memory_gb=4.0,
                description="Multilingual model with strong performance",
                best_for=["multilingual", "non-English tasks", "diverse languages"],
                chat_model=True,
                multilingual=True
            ),
            
            # Larger Models (Requires more memory)
            "mistral-7b": ModelInfo(
                name="mistralai/Mistral-7B-Instruct-v0.2",
                size="7B",
                memory_gb=16.0,
                description="High-quality instruction model",
                best_for=["high quality", "complex reasoning", "production"],
                chat_model=True
            ),
            "llama-3.1-8b": ModelInfo(
                name="meta-llama/Llama-3.1-8B-Instruct",
                size="8B",
                memory_gb=18.0,
                description="State-of-the-art instruction model",
                best_for=["best performance", "complex tasks", "production"],
                chat_model=True,
                requires_auth=True
            ),
            "qwen2-7b": ModelInfo(
                name="Qwen/Qwen2-7B-Instruct",
                size="7B",
                memory_gb=16.0,
                description="Powerful multilingual model",
                best_for=["multilingual", "high performance", "production"],
                chat_model=True,
                multilingual=True
            )
        }
    
    def _get_hardware_info(self) -> Dict[str, any]:
        """Get hardware information"""
        info = {
            "cpu_count": psutil.cpu_count(),
            "memory_gb": psutil.virtual_memory().total / (1024**3),
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
        }
        
        if torch.cuda.is_available():
            gpu_info = []
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpu_info.append({
                    "id": i,
                    "name": props.name,
                    "memory_gb": props.total_memory / (1024**3),
                    "compute_capability": f"{props.major}.{props.minor}"
                })
            info["gpus"] = gpu_info
            info["total_gpu_memory_gb"] = sum(gpu["memory_gb"] for gpu in gpu_info)
        
        return info
    
    def get_recommended_models(self, use_case: str = "general", 
                             max_memory_gb: Optional[float] = None) -> List[ModelInfo]:
        """
        Get recommended models based on use case and memory constraints
        
        Args:
            use_case: Type of task (chat, coding, multilingual, general)
            max_memory_gb: Maximum GPU memory available (auto-detected if None)
        
        Returns:
            List of recommended models sorted by suitability
        """
        if max_memory_gb is None:
            max_memory_gb = self.hardware_info.get("total_gpu_memory_gb", 4.0)
        
        suitable_models = []
        
        for model_key, model in self.models.items():
            # Check memory constraints
            if model.memory_gb > max_memory_gb:
                continue
            
            # Check use case suitability
            if use_case.lower() in model.best_for:
                suitable_models.append((model_key, model, 3))  # High priority
            elif any(uc in model.best_for for uc in ["general", "balanced"]):
                suitable_models.append((model_key, model, 2))  # Medium priority
            else:
                suitable_models.append((model_key, model, 1))  # Low priority
        
        # Sort by priority and memory efficiency
        suitable_models.sort(key=lambda x: (-x[2], x[1].memory_gb))
        
        return [model for _, model, _ in suitable_models]
    
    def get_optimal_config(self, model_key: str, use_4bit: bool = True) -> Dict:
        """
        Get optimal training configuration for a specific model
        
        Args:
            model_key: Key from self.models
            use_4bit: Whether to use 4-bit quantization
        
        Returns:
            Dictionary with optimal configuration
        """
        if model_key not in self.models:
            raise ValueError(f"Model {model_key} not found")
        
        model = self.models[model_key]
        gpu_memory = self.hardware_info.get("total_gpu_memory_gb", 4.0)
        
        # Base configuration
        config = {
            "model_name": model.name,
            "model_size": model.size,
            "use_4bit": use_4bit,
            "max_seq_length": 512,
            "batch_size": 1,
            "gradient_accumulation_steps": 8,
            "learning_rate": 2e-4,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.1,
            "num_epochs": 3
        }
        
        # Adjust based on model size and available memory
        memory_ratio = gpu_memory / model.memory_gb
        
        if memory_ratio > 2.0:  # Plenty of memory
            config.update({
                "batch_size": 2,
                "gradient_accumulation_steps": 4,
                "max_seq_length": 1024,
                "lora_r": 32
            })
        elif memory_ratio > 1.5:  # Good memory
            config.update({
                "batch_size": 2,
                "gradient_accumulation_steps": 4,
                "max_seq_length": 512
            })
        elif memory_ratio > 1.0:  # Just enough memory
            config.update({
                "batch_size": 1,
                "gradient_accumulation_steps": 8,
                "max_seq_length": 512
            })
        else:  # Limited memory
            config.update({
                "batch_size": 1,
                "gradient_accumulation_steps": 16,
                "max_seq_length": 256,
                "lora_r": 8
            })
        
        # Adjust for larger models
        if float(model.size.replace('B', '')) >= 7:
            config["learning_rate"] = 1e-4
            config["gradient_accumulation_steps"] *= 2
        
        return config
    
    def print_hardware_info(self):
        """Print detailed hardware information"""
        print("🖥️  Hardware Information:")
        print(f"   CPU Cores: {self.hardware_info['cpu_count']}")
        print(f"   System Memory: {self.hardware_info['memory_gb']:.1f} GB")
        print(f"   CUDA Available: {self.hardware_info['cuda_available']}")
        
        if self.hardware_info['cuda_available']:
            print(f"   GPU Count: {self.hardware_info['gpu_count']}")
            print(f"   Total GPU Memory: {self.hardware_info.get('total_gpu_memory_gb', 0):.1f} GB")
            
            for gpu in self.hardware_info.get('gpus', []):
                print(f"   GPU {gpu['id']}: {gpu['name']} ({gpu['memory_gb']:.1f} GB)")
    
    def print_model_recommendations(self, use_case: str = "general"):
        """Print model recommendations for a specific use case"""
        print(f"\n🎯 Recommended Models for '{use_case}':")
        
        models = self.get_recommended_models(use_case)
        if not models:
            print("   No models found for your hardware configuration.")
            return
        
        for i, model in enumerate(models[:5], 1):  # Show top 5
            memory_status = "✅" if model.memory_gb <= self.hardware_info.get('total_gpu_memory_gb', 0) else "⚠️"
            auth_required = "🔒" if model.requires_auth else ""
            
            print(f"   {i}. {model.name}")
            print(f"      Size: {model.size} | Memory: {model.memory_gb:.1f}GB {memory_status} {auth_required}")
            print(f"      Best for: {', '.join(model.best_for[:3])}")
            print(f"      {model.description}")
            print()
    
    def save_config(self, model_key: str, output_path: str = "training_config.json"):
        """Save optimal configuration to file"""
        config = self.get_optimal_config(model_key)
        
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"✅ Configuration saved to {output_path}")
        return config


def main():
    """Example usage of ModelSelector"""
    selector = ModelSelector()
    
    # Print hardware info
    selector.print_hardware_info()
    
    # Get recommendations for different use cases
    for use_case in ["general", "coding", "multilingual", "beginners"]:
        selector.print_model_recommendations(use_case)
    
    # Save config for recommended model
    models = selector.get_recommended_models("general")
    if models:
        config = selector.save_config("gemma-2b")
        print("Optimal configuration:", json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
