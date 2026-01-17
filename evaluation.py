"""
📊 Model Evaluation and Metrics Suite

This module provides comprehensive evaluation tools for fine-tuned LLMs:
- Training metrics tracking
- Model performance evaluation
- Comparison with baseline models
- Quality assessment metrics
- Interactive testing tools

Supported Evaluations:
- Perplexity calculation
- BLEU/ROUGE scores
- Custom evaluation datasets
- Human evaluation framework
"""

import torch
import numpy as np
import json
import time
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_metric
import logging
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """Container for evaluation results"""
    model_name: str
    dataset_name: str
    metrics: Dict[str, float]
    timestamp: str
    samples_evaluated: int
    avg_response_time: float

class ModelEvaluator:
    """Comprehensive model evaluation toolkit"""
    
    def __init__(self, model_path: str, tokenizer_path: Optional[str] = None):
        """
        Initialize evaluator with a model
        
        Args:
            model_path: Path to the model (HuggingFace model ID or local path)
            tokenizer_path: Path to tokenizer (defaults to model_path)
        """
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model and tokenizer
        self._load_model()
        
        # Initialize metrics
        self.bleu_metric = load_metric("bleu")
        self.rouge_metric = load_metric("rouge")
        
        # Store evaluation history
        self.evaluation_history = []
    
    def _load_model(self):
        """Load model and tokenizer"""
        logger.info(f"Loading model: {self.model_path}")
        
        try:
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
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def calculate_perplexity(self, text_samples: List[str]) -> float:
        """
        Calculate perplexity on given text samples
        
        Args:
            text_samples: List of text samples to evaluate
        
        Returns:
            Average perplexity score
        """
        self.model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for text in text_samples:
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                
                total_loss += loss.item() * inputs["input_ids"].size(1)
                total_tokens += inputs["input_ids"].size(1)
        
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return perplexity
    
    def evaluate_generation_quality(self, test_data: List[Dict], 
                                  max_length: int = 200) -> Dict[str, float]:
        """
        Evaluate generation quality against reference responses
        
        Args:
            test_data: List of dicts with 'instruction', 'input', 'output' keys
            max_length: Maximum generation length
        
        Returns:
            Dictionary with quality metrics
        """
        self.model.eval()
        predictions = []
        references = []
        response_times = []
        
        with torch.no_grad():
            for item in test_data:
                # Prepare prompt
                instruction = item['instruction']
                input_text = item.get('input', '')
                reference = item['output']
                
                prompt = f"Instruction: {instruction}\n"
                if input_text.strip():
                    prompt += f"Context: {input_text}\n"
                prompt += "Response:"
                
                # Time the generation
                start_time = time.time()
                
                # Generate response
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                
                response_time = time.time() - start_time
                response_times.append(response_time)
                
                # Decode response
                generated_text = self.tokenizer.decode(
                    outputs[0][inputs.input_ids.shape[-1]:],
                    skip_special_tokens=True
                )
                
                predictions.append([generated_text.split()])
                references.append([[reference]])
        
        # Calculate metrics
        bleu_score = self.bleu_metric.compute(predictions=predictions, references=references)
        rouge_scores = self.rouge_metric.compute(predictions=predictions, references=references)
        
        return {
            "bleu": bleu_score["bleu"],
            "rouge1": rouge_scores["rouge1"].mid.fmeasure,
            "rouge2": rouge_scores["rouge2"].mid.fmeasure,
            "rougeL": rouge_scores["rougeL"].mid.fmeasure,
            "avg_response_time": np.mean(response_times)
        }
    
    def evaluate_instruction_following(self, test_data: List[Dict]) -> Dict[str, float]:
        """
        Evaluate how well the model follows instructions
        
        Args:
            test_data: List of test examples with expected behaviors
        
        Returns:
            Dictionary with instruction following metrics
        """
        self.model.eval()
        scores = []
        
        with torch.no_grad():
            for item in test_data:
                instruction = item['instruction']
                expected_type = item.get('expected_type', 'text')
                
                # Generate response
                prompt = f"Instruction: {instruction}\nResponse:"
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                
                response = self.tokenizer.decode(
                    outputs[0][inputs.input_ids.shape[-1]:],
                    skip_special_tokens=True
                )
                
                # Score based on expected type
                score = self._score_instruction_following(response, expected_type, item)
                scores.append(score)
        
        return {
            "instruction_following_score": np.mean(scores),
            "success_rate": sum(1 for s in scores if s >= 0.7) / len(scores)
        }
    
    def _score_instruction_following(self, response: str, expected_type: str, item: Dict) -> float:
        """Score individual response based on expected behavior"""
        response_lower = response.lower()
        
        if expected_type == "code":
            # Check if response contains code-like patterns
            code_indicators = ["def ", "function", "class ", "import ", "```", "var ", "let ", "const "]
            score = sum(1 for indicator in code_indicators if indicator in response_lower) / len(code_indicators)
            return min(score * 2, 1.0)  # Normalize to 0-1
        
        elif expected_type == "list":
            # Check if response contains list formatting
            list_indicators = ["1.", "2.", "3.", "-", "•", "*"]
            score = sum(1 for indicator in list_indicators if indicator in response) / len(list_indicators)
            return min(score * 2, 1.0)
        
        elif expected_type == "explanation":
            # Check length and completeness
            if len(response) < 20:
                return 0.2
            elif len(response) < 50:
                return 0.5
            elif len(response) < 100:
                return 0.8
            else:
                return 1.0
        
        else:  # General text
            return 0.8 if len(response) > 10 else 0.4
    
    def run_comprehensive_evaluation(self, test_data_path: str, 
                                  output_path: str = "evaluation_results.json") -> EvaluationResult:
        """
        Run comprehensive evaluation suite
        
        Args:
            test_data_path: Path to test dataset
            output_path: Path to save results
        
        Returns:
            EvaluationResult object
        """
        logger.info(f"Starting comprehensive evaluation with {test_data_path}")
        
        # Load test data
        with open(test_data_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        # Calculate perplexity
        perplexity = self.calculate_perplexity([item['output'] for item in test_data[:10]])
        
        # Evaluate generation quality
        quality_metrics = self.evaluate_generation_quality(test_data[:20])
        
        # Evaluate instruction following
        instruction_metrics = self.evaluate_instruction_following(test_data[:15])
        
        # Combine all metrics
        all_metrics = {
            "perplexity": perplexity,
            **quality_metrics,
            **instruction_metrics
        }
        
        # Create result object
        result = EvaluationResult(
            model_name=self.model_path,
            dataset_name=test_data_path,
            metrics=all_metrics,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            samples_evaluated=len(test_data),
            avg_response_time=quality_metrics.get("avg_response_time", 0)
        )
        
        # Save results
        with open(output_path, 'w') as f:
            json.dump(result.__dict__, f, indent=2)
        
        self.evaluation_history.append(result)
        
        logger.info(f"✅ Evaluation complete. Results saved to {output_path}")
        return result
    
    def compare_models(self, model_configs: List[Dict], test_data_path: str) -> pd.DataFrame:
        """
        Compare multiple models on the same test set
        
        Args:
            model_configs: List of dicts with 'name' and 'path' keys
            test_data_path: Path to test dataset
        
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for config in model_configs:
            logger.info(f"Evaluating model: {config['name']}")
            
            # Temporarily load the model
            original_model = self.model
            original_tokenizer = self.tokenizer
            original_path = self.model_path
            
            self.model_path = config['path']
            self._load_model()
            
            # Run evaluation
            result = self.run_comprehensive_evaluation(
                test_data_path, 
                f"eval_{config['name'].replace('/', '_')}.json"
            )
            
            # Prepare result row
            row = {"model": config['name']}
            row.update(result.metrics)
            results.append(row)
            
            # Restore original model
            self.model = original_model
            self.tokenizer = original_tokenizer
            self.model_path = original_path
        
        # Create DataFrame
        df = pd.DataFrame(results)
        
        # Save comparison
        df.to_csv("model_comparison.csv", index=False)
        
        return df
    
    def plot_training_metrics(self, metrics_history: List[Dict], 
                            output_path: str = "training_metrics.png"):
        """
        Plot training metrics over time
        
        Args:
            metrics_history: List of metric dictionaries from training
            output_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Metrics Over Time', fontsize=16)
        
        # Extract metrics
        epochs = [m.get('epoch', i) for i, m in enumerate(metrics_history)]
        train_loss = [m.get('train_loss', 0) for m in metrics_history]
        eval_loss = [m.get('eval_loss', 0) for m in metrics_history]
        learning_rate = [m.get('learning_rate', 0) for m in metrics_history]
        
        # Plot losses
        axes[0, 0].plot(epochs, train_loss, label='Train Loss', marker='o')
        if eval_loss[0] > 0:
            axes[0, 0].plot(epochs, eval_loss, label='Eval Loss', marker='s')
        axes[0, 0].set_title('Training and Evaluation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot learning rate
        axes[0, 1].plot(epochs, learning_rate, marker='o', color='orange')
        axes[0, 1].set_title('Learning Rate Schedule')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Learning Rate')
        axes[0, 1].grid(True)
        
        # Plot perplexity if available
        perplexity = [m.get('perplexity', 0) for m in metrics_history]
        if perplexity[0] > 0:
            axes[1, 0].plot(epochs, perplexity, marker='o', color='green')
            axes[1, 0].set_title('Model Perplexity')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Perplexity')
            axes[1, 0].grid(True)
        
        # Plot sample generation quality if available
        bleu_scores = [m.get('bleu', 0) for m in metrics_history]
        if bleu_scores[0] > 0:
            axes[1, 1].plot(epochs, bleu_scores, marker='o', color='red')
            axes[1, 1].set_title('Generation Quality (BLEU)')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('BLEU Score')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"📊 Training metrics plot saved to {output_path}")
    
    def interactive_test(self):
        """Interactive testing interface"""
        print("🧪 Interactive Model Testing")
        print("Type 'quit' to exit\n")
        
        while True:
            prompt = input("Enter your prompt: ").strip()
            if prompt.lower() == 'quit':
                break
            
            if not prompt:
                continue
            
            # Generate response
            start_time = time.time()
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            response_time = time.time() - start_time
            
            response = self.tokenizer.decode(
                outputs[0][inputs.input_ids.shape[-1]:],
                skip_special_tokens=True
            )
            
            print(f"\n🤖 Response ({response_time:.2f}s):")
            print(response)
            print("\n" + "="*50 + "\n")


def create_test_dataset(output_path: str = "test_data.json"):
    """Create a comprehensive test dataset for evaluation"""
    test_data = [
        {
            "instruction": "What is machine learning?",
            "input": "",
            "output": "Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed.",
            "expected_type": "explanation"
        },
        {
            "instruction": "Write a Python function to calculate factorial.",
            "input": "",
            "output": "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
            "expected_type": "code"
        },
        {
            "instruction": "List the main types of machine learning.",
            "input": "",
            "output": "1. Supervised Learning\n2. Unsupervised Learning\n3. Reinforcement Learning\n4. Semi-supervised Learning",
            "expected_type": "list"
        },
        {
            "instruction": "Explain overfitting in machine learning.",
            "input": "",
            "output": "Overfitting occurs when a model learns the training data too well, including noise and random fluctuations, resulting in poor generalization to new data.",
            "expected_type": "explanation"
        },
        {
            "instruction": "What is the difference between classification and regression?",
            "input": "",
            "output": "Classification predicts discrete categories or classes, while regression predicts continuous numerical values. For example, classifying emails as spam/not spam is classification, while predicting house prices is regression.",
            "expected_type": "explanation"
        }
    ]
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✅ Test dataset created: {output_path}")
    return test_data


def main():
    """Example usage"""
    # Create test dataset
    test_data = create_test_dataset()
    
    # Example evaluation (would need actual model path)
    # evaluator = ModelEvaluator("path/to/model")
    # result = evaluator.run_comprehensive_evaluation("test_data.json")
    # print(f"Evaluation Results: {result.metrics}")
    
    print("📊 Evaluation utilities ready!")
    print("Usage:")
    print("1. evaluator = ModelEvaluator('path/to/model')")
    print("2. result = evaluator.run_comprehensive_evaluation('test_data.json')")
    print("3. evaluator.interactive_test()")


if __name__ == "__main__":
    main()
