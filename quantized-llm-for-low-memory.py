from transformers import BitsAndBytesConfig

class QuantizedLLM:
    """Load large models with 4-bit quantization for lower memory usage"""
    
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct-v0.2"):
        """
        Larger models that benefit from quantization:
        - mistralai/Mistral-7B-Instruct-v0.2 (7B)
        - meta-llama/Llama-2-7b-chat-hf (7B) - Requires HF approval
        - tiiuae/falcon-7b-instruct (7B)
        """
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True
        )
        
    def chat(self, messages, max_new_tokens=512):
        """
        messages format: [{"role": "user", "content": "Hello"}]
        """
        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True
        ).to(self.model.device)
        
        outputs = self.model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True
        )
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response