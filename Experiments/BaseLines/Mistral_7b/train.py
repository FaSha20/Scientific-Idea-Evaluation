from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import torch

# model_name = "mistralai/Mistral-7B-Instruct-v0.1"
model_name = "/home/fshahhosseini/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.1/snapshots/ec5deb64f2c6e6fa90c1abf74a91d5c93a9669ca"

# 🧩 1. Load your dataset
dataset = load_dataset("json", data_files={
    "train": "/home/fshahhosseini/deepReview/Review5k/train.jsonl",
    "test": "/home/fshahhosseini/deepReview/Review5k/test.jsonl"
})

system_prompt = """You are an expert academic reviewer tasked with providing a thorough and balanced evaluation of research papers. For each paper submitted, conduct a comprehensive review addressing the following aspects:
1. Summary: Briefly outline main points and objectives.
2. Soundness: Briefly assess methodology and logical consistency.
3. Presentation: Briefly evaluate clarity, organization, and visual aids.
4. Contribution: Briefly analyze significance and novelty in the field.
5. Strengths: Briefly identify the paper's strongest aspects.
6. Weaknesses: Briefly point out areas for improvement.
7. Questions: Briefly pose questions for the authors.
8. Rating: Score 1-10, justify your rating.
9. Meta Review: (Accept/Reject) Provide overall assessment and recommendation.

Maintain objectivity and provide specific examples from the paper to support your evaluation. Return your response in **exactly** this structured format, using the numbered sections and headers as given above.
"""

# 🧩 2. Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

# 🧩 3. Build chat-style training examples
def build_chat(example):
    """
    Combine system, user, and assistant messages into a full chat example.
    You can also dynamically include title, decision, etc. if relevant.
    """
    messages = [
        {"role": "system", "content": system_prompt}, 
        example["messages"][1]
    ]
    review_text = example["review_contexts"][0]["content"]

    # sections = review_text.split("\n\n###")
    # for section in sections[1:]:
    #     messages.append({"role": "assistant", "content": f"### {section.strip()}"})

    # messages.append({"role": "assistant", "content": example['decision']})
    messages.append({"role": "assistant", "content": review_text})

    # Convert chat messages to text in the model’s chat format
    chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    chat_text += tokenizer.eos_token 

    return {"text": chat_text}


dataset = dataset.map(build_chat)


# 🧩 4. Tokenize for causal LM training
def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=1024,
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized = dataset.map(tokenize, batched=True)
tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# 🧩 5. Load model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    load_in_8bit=True,
    local_files_only=True
)

# 🧩 6. Apply LoRA fine-tuning
config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, config)

# 🧩 7. Training setup
training_args = TrainingArguments(
    output_dir="./mistral-7b-finetuned2-lora",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    learning_rate=2e-4,
    num_train_epochs=2,
    fp16=True,
    eval_strategy="steps",    # 👈 Evaluate periodically
    eval_steps=100,
    logging_steps=10,
    save_steps=1000,
    save_total_limit=1,
    report_to="none",
    logging_dir="./logs"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
)

trainer.train()

# 🧩 8. Save LoRA adapter
model.save_pretrained("./mistral-7b-finetuned2-lora")
