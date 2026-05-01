import json
import re
import os
import sys

input_file = sys.argv[1]
output_file = sys.argv[2]

with open(input_file, "r") as f:
    raw = f.read()

examples = []
skipped = 0

blocks = raw.strip().split("---")

for block in blocks:
    block = block.strip()
    if not block:
        continue
    
    # Fix line wrapping — join lines that aren't field headers
    lines = block.split("\n")
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith(("QUESTION:", "ANSWER:", "CONFIDENCE:", "SOURCE:")):
            cleaned_lines.append(line)
        else:
            # This is a wrapped continuation of the previous line
            if cleaned_lines:
                cleaned_lines[-1] += " " + line
    
    # Extract fields
    fields = {}
    for line in cleaned_lines:
        if ":" in line:
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    
    # Validate all fields present
    if not all(k in fields for k in ["QUESTION", "ANSWER", "CONFIDENCE", "SOURCE"]):
        skipped += 1
        continue
    
    examples.append(fields)

print(f"Parsed: {len(examples)} valid examples, skipped: {skipped}")

training_data = []

for ex in examples:
    question = ex["QUESTION"]
    answer = ex["ANSWER"]
    confidence = ex["CONFIDENCE"].lower()
    source = ex["SOURCE"].lower()

    formatted = (
        f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
        f"{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
        f"ANSWER: {answer}\n"
        f"CONFIDENCE: {confidence}\n"
        f"SOURCE: {source}<|eot_id|>"
    )

    training_data.append({"text": formatted})

with open(output_file, "w") as f:
    json.dump(training_data, f, indent=2)

print(f"Saved {len(training_data)} training examples to {output_file}")
print("\nSample entry:")
print(training_data[0]["text"])
