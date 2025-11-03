from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
from datasets import load_dataset

# Base model + your LoRA adapter
base_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
adapter_path = "./tinyllama-lora-reviews-structured"

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

# Base model (load to GPU)
model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    device_map="auto",             # automatically uses your 4090
    torch_dtype=torch.float16,
    local_files_only=True,
    load_in_8bit=True              # or False for full precision
)

# Load your fine-tuned adapter
model = PeftModel.from_pretrained(model, adapter_path)
model.eval()

survey = """Large Language Models for Scientific Idea Generation:
A Creativity-Centered Survey\\ abstract:  Scientific idea generation lies at the heart of scientific discovery and has driven human progress—whether by solving unsolved problems or proposing novel hypotheses to explain unknown phenomena. Unlike standard scientific reasoning or general
creative generation, idea generation in science is a multi-objective and open-ended
task, where the novelty of a contribution is as essential as its empirical soundness.
Large language models (LLMs) have recently emerged as promising generators of
scientific ideas, capable of producing coherent and factual outputs with surprising
intuition and acceptable reasoning, yet their creative capacity remains inconsistent and poorly understood. This survey provides a structured synthesis of methods for LLM-driven scientific ideation, examining how different approaches balance creativity with scientific soundness. We categorize existing methods into five
complementary families: external knowledge augmentation, prompt-based distributional steering, inference-time search, multi-agent collaboration, and parameterlevel adaptation. To interpret their contributions, we employ two complementary
frameworks: Boden’s taxonomy of combinatorial, exploratory, and transformational creativity to characterize the level of ideas each family expected to generate,
and Rhodes’ 4Ps framework—Person, Process, Press and Product—to locate the
aspect or source of creativity each method emphasizes. By aligning methodological
advances with creativity frameworks, this survey clarifies the state of the field and
outlines key directions toward reliable, systematic, and transformative applications
of LLMs in scientific discovery."""

with open("/home/fshahhosseini/deepReview/docs/rollTheDice.txt", "r") as f:
    roll = f.read()




def build_chat(example):
    """
    Combine system, user, and assistant messages into a full chat example.
    You can also dynamically include title, decision, etc. if relevant.
    """
    messages = example["messages"][:2] # Take system + user messages

    review_text = example["review_contexts"][0]["content"]

    sections = review_text.split("\n\n###")
    for section in sections[1:]:
        messages.append({"role": "assistant", "content": f"### {section.strip()}"})

    messages.append({"role": "assistant", "content": example['decision']})

    # Convert chat messages to text in the model’s chat format
    chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    chat_text += tokenizer.eos_token 

    return {"text": chat_text}

dataset = load_dataset("json", data_files={
    "train": "/home/fshahhosseini/deepReview/Review5k/train.jsonl",
    "test": "/home/fshahhosseini/deepReview/Review5k/test.jsonl"
})
dataset = dataset.map(build_chat)

for data in dataset['test']:
    survey = data['text']
    messages = [
        {"role": "system", "content": "You are an expert academic reviewer tasked with providing a thorough and balanced evaluation of research papers. For each paper submitted, conduct a comprehensive review addressing the following aspects:\n\n1. Summary: Briefly outline main points and objectives.\n2. Soundness: Assess methodology and logical consistency.\n3. Presentation: Evaluate clarity, organization, and visual aids.\n4. Contribution: Analyze significance and novelty in the field.\n5. Strengths: Identify the paper's strongest aspects.\n6. Weaknesses: Point out areas for improvement.\n7. Questions: Pose questions for the authors.\n8. Rating: Score 1-10, justify your rating.\n9. Meta Review: Provide overall assessment and recommendation (Accept/Reject).\n\nMaintain objectivity and provide specific examples from the paper to support your evaluation.\n\nYou need to fill out **4** review opinions."}, 
        {"role": "user", "content": survey}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True  # tells the model to start generating as assistant
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2000,   # adjust for desired length
            temperature=0.7,      # creativity control
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )

    # Decode output
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

    with open("review_output.txt", "a") as f:
        f.write(">>>>>  TinyLlama_1b, lora-causal")
        f.write(tokenizer.decode(outputs[0], skip_special_tokens=True))
        f.write("\n====================\n") 