# Note: paths in this script reflect the original development environment.
# See fine_tuning_practice/README.md for context on this run.

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
from datasets import Dataset
import warnings
import json
warnings.filterwarnings("ignore")

model_name = "meta-llama/Llama-3.2-3B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"


print("Loading model in 4bit...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

with open("os.path.expanduser("~") + "/sovereign-llm/fine_tuning_practice/training_data/run_05_attempt/parsed.json"") as f:
    raw_data = json.load(f)

def format_example(example):
    text = example["text"]
    # Extract question and answer from our format
    parts = text.split("<|start_header_id|>assistant<|end_header_id|>\n")
    question_part = parts[0].split("<|start_header_id|>user<|end_header_id|>\n")[1].split("<|eot_id|>")[0]
    answer_part = parts[1].replace("<|eot_id|>", "").strip()
    
    messages = [
        {"role": "user", "content": question_part},
        {"role": "assistant", "content": answer_part}
    ]
    
    return {"text": tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )}

formatted_data = [format_example(ex) for ex in raw_data]
dataset = Dataset.from_list(formatted_data)
print(f"Loaded {len(dataset)} training examples")

# Verify one example
print("\nSample formatted example:")
print(repr(dataset[0]["text"]))

print(f"Loaded {len(dataset)} training examples")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    args=TrainingArguments(
        output_dir="./results",
        num_train_epochs=5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=1,
        save_strategy="no",
    ),
    max_seq_length=256,
)

print("Starting training...")
trainer.train()

print("Saving adapter...")
model.save_pretrained("./runs/run_05/adapter")
tokenizer.save_pretrained("./runs/run_05/adapter")
print("Done.")
