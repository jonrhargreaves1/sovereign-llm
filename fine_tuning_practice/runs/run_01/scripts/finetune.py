# Note: paths in this script reflect the original development environment.
# See fine_tuning_practice/README.md for context on this run.

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
from datasets import Dataset
import warnings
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

data = [
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWhat is the capital of France?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nANSWER: Paris is the capital of France.\nCONFIDENCE: high\nSOURCE: Geographic fact<|eot_id|>"},
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWhat is 2 + 2?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nANSWER: 2 + 2 equals 4.\nCONFIDENCE: high\nSOURCE: Basic arithmetic<|eot_id|>"},
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWho wrote Hamlet?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nANSWER: William Shakespeare wrote Hamlet.\nCONFIDENCE: high\nSOURCE: Literary history<|eot_id|>"},
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWhat is the largest planet?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nANSWER: Jupiter is the largest planet in our solar system.\nCONFIDENCE: high\nSOURCE: Astronomy fact<|eot_id|>"},
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWhat language is spoken in Brazil?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nANSWER: Portuguese is the official language of Brazil.\nCONFIDENCE: high\nSOURCE: Geographic fact<|eot_id|>"},
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWhat is the boiling point of water?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nANSWER: Water boils at 100 degrees Celsius at sea level.\nCONFIDENCE: high\nSOURCE: Chemistry fact<|eot_id|>"},
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWho invented the telephone?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nANSWER: Alexander Graham Bell is credited with inventing the telephone.\nCONFIDENCE: medium\nSOURCE: Historical record, disputed by some historians<|eot_id|>"},
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nWhat is the speed of light?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\nANSWER: The speed of light is approximately 299,792,458 metres per second.\nCONFIDENCE: high\nSOURCE: Physics constant<|eot_id|>"},
]

dataset = Dataset.from_list(data)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    args=TrainingArguments(
        output_dir="./results",
        num_train_epochs=10,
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
model.save_pretrained("./adapters/structured_response")
tokenizer.save_pretrained("./adapters/structured_response")
print("Done.")
