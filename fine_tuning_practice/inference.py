# Note: paths in this script reflect the original development environment.
# See fine_tuning_practice/README.md for context on this run.

import warnings
warnings.filterwarnings("ignore")

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os
import sys


run = sys.argv[1] if len(sys.argv) > 1 else "run_05"
adapter_path = os.path.expanduser("~") + f"/sovereign-llm/fine_tuning_practice/runs/{run}/adapter"
base_model_name = "meta-llama/Llama-3.2-3B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

print("Loading tokenizer...")
load_start = time.time()

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    quantization_config=bnb_config,
    device_map="auto",
)

print("Loading adapter...")
model = PeftModel.from_pretrained(model, adapter_path)
model.eval()

load_time = time.time() - load_start
print(f"Model loaded in {load_time:.2f} seconds")

def generate(prompt, max_new_tokens=200):
    formatted = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"

    inputs = tokenizer(formatted, return_tensors="pt").to("cuda")
    input_token_count = inputs["input_ids"].shape[1]

    gen_start = time.time()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        )

    gen_time = time.time() - gen_start
    output_tokens = outputs.shape[1] - input_token_count
    tokens_per_second = output_tokens / gen_time

    response = tokenizer.decode(outputs[0][input_token_count:], skip_special_tokens=True)

    return response, output_tokens, gen_time, tokens_per_second

test_questions = [
    "What is the capital of Japan?",
    "What is SQL injection?",
    "Who was Julius Caesar?",
    "What is a firewall?",
]

print("\n" + "="*60)
print("BENCHMARK RESULTS")
print("="*60)
print(f"Model load time: {load_time:.2f} seconds")
print(f"VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print("="*60)

total_tokens = 0
total_time = 0

for question in test_questions:
    print(f"\nQ: {question}")
    response, tokens, gen_time, tps = generate(question)
    print(f"A: {response}")
    print(f"   [{tokens} tokens in {gen_time:.2f}s = {tps:.1f} tokens/sec]")
    total_tokens += tokens
    total_time += gen_time

print("\n" + "="*60)
print(f"AVERAGE: {total_tokens/total_time:.1f} tokens/sec across {len(test_questions)} questions")
print(f"TOTAL tokens generated: {total_tokens}")
print(f"TOTAL generation time: {total_time:.2f} seconds")
print("="*60)
