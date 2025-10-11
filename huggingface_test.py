from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from pathlib import Path

model_path = Path.home() / "mistral_models" / "7B-Instruct-v0.3"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)

# Test prompt
prompt = "Explain why the sky is blue."

# Encode and generate
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7
    )

# Decode response
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("🤖 Model Response:\n", response)
