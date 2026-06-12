from datasets import load_dataset
import pandas as pd

def load_conversations(n=1000):
    ds = load_dataset("knkarthick/dialogsum")
    df = ds['train'].to_pandas()
    df = df.head(n)
    print(f"Loaded {len(df)} conversations")
    print(f"Columns: {df.columns.tolist()}")
    print(df.head())
    return df

if __name__ == "__main__":
    df = load_conversations()