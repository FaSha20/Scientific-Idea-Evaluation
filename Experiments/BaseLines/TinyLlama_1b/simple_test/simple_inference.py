from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import torch
import math
from datasets import load_dataset
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

base_model_name = "/home/fshahhosseini/.cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6"
finetuned_dir = "./tinyllama-dolly-lora"

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(base_model_name, dtype=torch.float16, device_map="auto")

# Load fine-tuned model (base + LoRA adapter)
ft_model = AutoModelForCausalLM.from_pretrained(base_model_name, dtype=torch.float16, device_map="auto")
ft_model = PeftModel.from_pretrained(ft_model, finetuned_dir)
ft_model.print_trainable_parameters()

# Define a test prompt
prompt = "### Instruction:\nWho gave the UN the land in NY to build their HQ?\n\n### Response:\n"
print(f"Prompt: {prompt}\n")

# Generation parameters
gen_kwargs = dict(max_new_tokens=100, repetition_penalty=10.0)

# Generate from both
print("=== BASE MODEL ===")
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
base_out = base_model.generate(**inputs, **gen_kwargs)
print(tokenizer.decode(base_out[0], skip_special_tokens=True)[len(prompt):])

print("\n=== FINE-TUNED MODEL ===")
ft_out = ft_model.generate(**inputs, **gen_kwargs)
print(tokenizer.decode(ft_out[0], skip_special_tokens=True)[len(prompt):])





# Load a small evaluation dataset (e.g., 100 samples from Dolly)
# eval_data = load_dataset("databricks/databricks-dolly-15k", split="train[:1%]")

# def tokenize_eval(example):
#     return tokenizer(example["response"], truncation=True, max_length=512)
# eval_dataset = eval_data.map(tokenize_eval, batched=False)

# def compute_perplexity(model):
#     model.eval()
#     losses = []
#     for example in eval_dataset:
#         input_ids = torch.tensor(example["input_ids"]).unsqueeze(0).to("cuda")
#         with torch.no_grad():
#             outputs = model(input_ids, labels=input_ids)
#         losses.append(outputs.loss.item())
#     return math.exp(sum(losses)/len(losses))

# print("Base model PPL:", compute_perplexity(base_model))
# print("Fine-tuned model PPL:", compute_perplexity(ft_model))