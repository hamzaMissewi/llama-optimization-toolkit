# ============================================================================
# COMPLETE GUIDE: Small Language Models, LLMs, and RAG with Hugging Face
# ============================================================================

"""
INSTALLATION REQUIREMENTS:
pip install transformers accelerate bitsandbytes sentence-transformers
pip install langchain langchain-community chromadb faiss-cpu
pip install torch pypdf python-dotenv gradio
"""

# ============================================================================
# PART 1: BASIC LLM SETUP WITH HUGGING FACE
# ============================================================================

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

class BasicLLM:
    """Simple wrapper for Hugging Face language models"""
    
    def __init__(self, model_name="microsoft/phi-2"):
        """
        Popular small models:
        - microsoft/phi-2 (2.7B) - Great for coding
        - TinyLlama/TinyLlama-1.1B-Chat-v1.0 (1.1B) - Very small
        - stabilityai/stablelm-2-1_6b (1.6B) - Good general purpose
        - google/gemma-2b-it (2B) - Google's small model
        """
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        
    def generate(self, prompt, max_length=200, temperature=0.7):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.95
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)