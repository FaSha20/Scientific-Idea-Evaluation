import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

# ===== 1. Load base model and tokenizer =====
model_name = "/home/fshahhosseini/.cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6"
tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    local_files_only=True,
)

# ===== 2. Apply LoRA configuration =====
lora_config = LoraConfig(
    r=8,                 # LoRA rank
    lora_alpha=32,       # scaling
    target_modules=["q_proj", "v_proj"],  # works well for LLaMA-type models
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ===== 3. Load and preprocess dataset =====
dataset = load_dataset("databricks/databricks-dolly-15k")

i = 0

def format_example(example):
    global i
    i += 1
    # Concatenate instruction + context + response for simple fine-tuning
    prompt = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['response']}"
    if i < 10:
        print(prompt)
    tokenized = tokenizer(
        prompt,
        truncation=True,
        max_length=512,
        padding="max_length",
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_dataset = dataset.map(format_example, batched=False, remove_columns=dataset["train"].column_names)
train_dataset = tokenized_dataset["train"]

# ===== 4. Training setup =====
training_args = TrainingArguments(
    output_dir="./tinyllama-dolly-lora",
    overwrite_output_dir=True,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    warmup_steps=50,
    fp16=True,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    eval_strategy="no",
    optim="paged_adamw_8bit",  # efficient optimizer from bitsandbytes
    report_to="none",
)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# ===== 5. Trainer =====
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator,
)

# ===== 6. Fine-tune =====
trainer.train()

# ===== 7. Save final adapter + tokenizer =====
if isinstance(model, PeftModel):
    model.save_pretrained("./tinyllama-dolly-lora")
else:
    # sometimes Trainer unwraps it; rewrap manually
    model = get_peft_model(model, lora_config)
    model.save_pretrained("./tinyllama-dolly-lora")

tokenizer.save_pretrained("./tinyllama-dolly-lora")
print("\n✅ LoRA adapter saved to ./tinyllama-dolly-lora")