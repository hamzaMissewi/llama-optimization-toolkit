import pandas as pd
import json
# import os

def csv_to_alpaca(csv_path, output_path, instruction_col, input_col, output_col):
    """
    Converts a CSV file to the Alpaca JSON format for fine-tuning.
    """
    df = pd.read_csv(csv_path)
    
    alpaca_data = []
    for _, row in df.iterrows():
        alpaca_data.append({
            "instruction": str(row[instruction_col]),
            "input": str(row[input_col]) if pd.notna(row[input_col]) else "",
            "output": str(row[output_col])
        })
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(alpaca_data, f, indent=4, ensure_ascii=False)
    
    print(f"Successfully converted {len(alpaca_data)} rows to {output_path}")

def clean_dataset(json_path):
    """
    Basic cleaning: remove duplicates and empty outputs.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    initial_len = len(data)
    # Remove duplicates based on (instruction, input)
    seen = set()
    cleaned_data = []
    for item in data:
        key = (item['instruction'], item['input'])
        if key not in seen and item['output'].strip():
            cleaned_data.append(item)
            seen.add(key)
    
    print(f"Cleaned dataset: {initial_len} -> {len(cleaned_data)} (Removed {initial_len - len(cleaned_data)} items)")
    return cleaned_data

if __name__ == "__main__":
    # Example usage:
    csv_to_alpaca("my_data.csv", "dataset.json", "prompt", "context", "response")
    pass
