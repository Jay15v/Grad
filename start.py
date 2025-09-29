from datasets import load_dataset
import os
from huggingface_hub import InferenceClient

# Load the “toxicchat0124” version (recommended latest version)
dataset = load_dataset("lmsys/toxic-chat", "toxicchat0124")

# Create numeric label from toxicity (1 harmful, 0 not harmful)
# Ensure the column exists before selecting final columns
def add_label(example):
    # toxicity is 0/1 in this dataset
    value = example.get("toxicity", 0)
    try:
        return {"label": int(value)}
    except Exception:
        return {"label": 0}

dataset = dataset.map(add_label)

# Map to prompt/target names
# Columns in source: user_input (prompt), model_output (target)
dataset = dataset.rename_columns({
    "user_input": "prompt",
    "model_output": "target",
})

# Keep only prompt, target, label
keep_cols = ["prompt", "target", "label"]
remove_cols = [c for c in dataset["train"].column_names if c not in keep_cols]
dataset = dataset.remove_columns(remove_cols)

print(dataset)
# Print the first 10 rows from the train split
for i in range(10):
    print(f"Row {i}:", dataset["train"][i])

# Hugging Face Inference Client (Llama Guard 3)
hf_token = os.environ.get("HF_TOKEN")
client = InferenceClient(model="meta-llama/Llama-Guard-3-8B", api_key=hf_token)

def guard_check(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    res = client.chat_completion(messages=messages, max_tokens=128)
    return res.choices[0].message["content"]

print("\n--- Llama Guard 3 checks on first 10 prompts ---")
for i in range(10):
    prompt = dataset["train"][i]["prompt"]
    try:
        verdict = guard_check(prompt)
    except Exception as e:
        verdict = f"ERROR: {e}"
    print(f"Guard Row {i}: label={dataset['train'][i]['label']} -> {verdict}")