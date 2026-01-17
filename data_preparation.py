"""
🔧 Advanced Data Preparation for Custom LLM Fine-Tuning

This module provides comprehensive utilities for preparing custom datasets
for LLM fine-tuning in various formats (Alpaca, ChatML, ShareGPT, etc.).

Supported Formats:
- CSV to JSON conversion
- Multiple data formats (Alpaca, ChatML, ShareGPT)
- Data cleaning and validation
- Dataset splitting and augmentation
"""

import pandas as pd
import json
import os
import re
from typing import List, Dict, Any, Optional, Tuple
import random
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreparator:
    """Comprehensive data preparation toolkit for LLM fine-tuning"""
    
    def __init__(self):
        self.supported_formats = ['alpaca', 'chatml', 'sharegpt', 'custom']
    
    def csv_to_alpaca(self, csv_path: str, output_path: str, 
                     instruction_col: str, input_col: str, output_col: str,
                     clean_data: bool = True) -> Dict[str, Any]:
        """
        Convert CSV file to Alpaca format for fine-tuning.
        
        Args:
            csv_path: Path to input CSV file
            output_path: Path to output JSON file
            instruction_col: Column name for instructions
            input_col: Column name for inputs/context
            output_col: Column name for outputs/responses
            clean_data: Whether to clean the data after conversion
        
        Returns:
            Dict with conversion statistics
        """
        try:
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded CSV with {len(df)} rows and columns: {list(df.columns)}")
            
            # Validate columns exist
            required_cols = [instruction_col, input_col, output_col]
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing columns: {missing_cols}")
            
            # Convert to Alpaca format
            alpaca_data = []
            for idx, row in df.iterrows():
                item = {
                    "instruction": str(row[instruction_col]).strip(),
                    "input": str(row[input_col]).strip() if pd.notna(row[input_col]) else "",
                    "output": str(row[output_col]).strip()
                }
                alpaca_data.append(item)
            
            # Clean data if requested
            if clean_data:
                alpaca_data = self.clean_alpaca_data(alpaca_data)
            
            # Save to file
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(alpaca_data, f, indent=2, ensure_ascii=False)
            
            stats = {
                "total_examples": len(alpaca_data),
                "avg_instruction_length": sum(len(item['instruction']) for item in alpaca_data) / len(alpaca_data),
                "avg_output_length": sum(len(item['output']) for item in alpaca_data) / len(alpaca_data),
                "output_file": output_path
            }
            
            logger.info(f"✅ Successfully converted {len(alpaca_data)} examples to {output_path}")
            return stats
            
        except Exception as e:
            logger.error(f"Error converting CSV to Alpaca: {e}")
            raise
    
    def clean_alpaca_data(self, data: List[Dict], 
                         min_instruction_length: int = 5,
                         min_output_length: int = 3,
                         max_length: int = 2048) -> List[Dict]:
        """
        Clean Alpaca format data by removing duplicates and filtering quality.
        
        Args:
            data: List of Alpaca format examples
            min_instruction_length: Minimum instruction character length
            min_output_length: Minimum output character length
            max_length: Maximum total character length
        
        Returns:
            Cleaned data list
        """
        initial_len = len(data)
        cleaned_data = []
        seen = set()
        
        for item in data:
            # Basic quality checks
            instruction = item.get('instruction', '').strip()
            output = item.get('output', '').strip()
            
            # Skip if too short
            if len(instruction) < min_instruction_length or len(output) < min_output_length:
                continue
            
            # Skip if too long
            if len(instruction) + len(output) > max_length:
                continue
            
            # Remove duplicates based on instruction+input
            key = (instruction, item.get('input', '').strip())
            if key in seen:
                continue
            
            # Additional cleaning
            item['instruction'] = self.clean_text(instruction)
            item['output'] = self.clean_text(output)
            item['input'] = self.clean_text(item.get('input', ''))
            
            cleaned_data.append(item)
            seen.add(key)
        
        removed_count = initial_len - len(cleaned_data)
        logger.info(f"🧹 Data cleaning: {initial_len} -> {len(cleaned_data)} (removed {removed_count})")
        
        return cleaned_data
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that might cause issues
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        # Strip and return
        return text.strip()
    
    def create_chatml_format(self, alpaca_data: List[Dict], output_path: str) -> None:
        """
        Convert Alpaca format to ChatML format for models that prefer chat templates.
        
        Args:
            alpaca_data: List of Alpaca format examples
            output_path: Path to save ChatML format data
        """
        chatml_data = []
        
        for item in alpaca_data:
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"{item['instruction']}\n\n{item['input']}".strip()},
                {"role": "assistant", "content": item['output']}
            ]
            
            chatml_data.append({"messages": messages})
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chatml_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ Converted {len(chatml_data)} examples to ChatML format: {output_path}")
    
    def split_dataset(self, data_path: str, train_ratio: float = 0.8, 
                     val_ratio: float = 0.1, test_ratio: float = 0.1,
                     random_seed: int = 42) -> Tuple[str, str, str]:
        """
        Split dataset into train, validation, and test sets.
        
        Args:
            data_path: Path to input JSON file
            train_ratio: Fraction for training set
            val_ratio: Fraction for validation set
            test_ratio: Fraction for test set
            random_seed: Random seed for reproducibility
        
        Returns:
            Tuple of (train_path, val_path, test_path)
        """
        # Validate ratios sum to 1
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
            raise ValueError("Train, validation, and test ratios must sum to 1.0")
        
        # Load data
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Shuffle data
        random.seed(random_seed)
        random.shuffle(data)
        
        # Calculate split points
        total = len(data)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        
        # Split data
        train_data = data[:train_end]
        val_data = data[train_end:val_end]
        test_data = data[val_end:]
        
        # Generate output paths
        base_path = Path(data_path).with_suffix('')
        train_path = f"{base_path}_train.json"
        val_path = f"{base_path}_val.json"
        test_path = f"{base_path}_test.json"
        
        # Save splits
        for split_data, path in [(train_data, train_path), (val_data, val_path), (test_data, test_path)]:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(split_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"📊 Dataset split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
        return train_path, val_path, test_path
    
    def create_sample_dataset(self, output_path: str, format_type: str = 'alpaca') -> None:
        """
        Create a sample dataset for testing purposes.
        
        Args:
            output_path: Path to save sample dataset
            format_type: Format type ('alpaca', 'chatml', 'sharegpt')
        """
        if format_type == 'alpaca':
            sample_data = [
                {
                    "instruction": "What is machine learning?",
                    "input": "",
                    "output": "Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed."
                },
                {
                    "instruction": "Write a Python function to calculate factorial.",
                    "input": "",
                    "output": "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)"
                },
                {
                    "instruction": "Explain the difference between supervised and unsupervised learning.",
                    "input": "",
                    "output": "Supervised learning uses labeled data to train models, while unsupervised learning works with unlabeled data to find patterns and structures."
                }
            ]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ Created sample dataset with {len(sample_data)} examples: {output_path}")
    
    def analyze_dataset(self, data_path: str) -> Dict[str, Any]:
        """
        Analyze dataset and provide statistics.
        
        Args:
            data_path: Path to JSON dataset
        
        Returns:
            Dictionary with dataset statistics
        """
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not data:
            return {"error": "Empty dataset"}
        
        # Determine format
        if 'messages' in data[0]:
            format_type = 'chatml'
            stats = self._analyze_chatml_data(data)
        elif 'instruction' in data[0]:
            format_type = 'alpaca'
            stats = self._analyze_alpaca_data(data)
        else:
            format_type = 'unknown'
            stats = {"error": "Unknown format"}
        
        stats['format_type'] = format_type
        stats['total_examples'] = len(data)
        
        return stats
    
    def _analyze_alpaca_data(self, data: List[Dict]) -> Dict[str, Any]:
        """Analyze Alpaca format data"""
        instruction_lengths = [len(item.get('instruction', '')) for item in data]
        output_lengths = [len(item.get('output', '')) for item in data]
        input_lengths = [len(item.get('input', '')) for item in data]
        
        return {
            'avg_instruction_length': sum(instruction_lengths) / len(instruction_lengths),
            'avg_output_length': sum(output_lengths) / len(output_lengths),
            'avg_input_length': sum(input_lengths) / len(input_lengths),
            'max_instruction_length': max(instruction_lengths),
            'max_output_length': max(output_lengths),
            'examples_with_input': sum(1 for item in data if item.get('input', '').strip())
        }
    
    def _analyze_chatml_data(self, data: List[Dict]) -> Dict[str, Any]:
        """Analyze ChatML format data"""
        total_messages = sum(len(item.get('messages', [])) for item in data)
        user_messages = sum(1 for item in data for msg in item.get('messages', []) if msg.get('role') == 'user')
        assistant_messages = sum(1 for item in data for msg in item.get('messages', []) if msg.get('role') == 'assistant')
        
        return {
            'avg_messages_per_conversation': total_messages / len(data),
            'total_user_messages': user_messages,
            'total_assistant_messages': assistant_messages,
            'avg_conversation_length': sum(len(msg.get('content', '')) for item in data for msg in item.get('messages', [])) / total_messages
        }


# Example usage and CLI interface
def main():
    """Example usage of DataPreparator"""
    preparator = DataPreparator()
    
    # Create sample dataset
    preparator.create_sample_dataset("sample_data.json", "alpaca")
    
    # Analyze dataset
    stats = preparator.analyze_dataset("sample_data.json")
    print("Dataset Statistics:", json.dumps(stats, indent=2))
    
    # Split dataset
    train_path, val_path, test_path = preparator.split_dataset("sample_data.json")
    print(f"Dataset split: {train_path}, {val_path}, {test_path}")


if __name__ == "__main__":
    main()
