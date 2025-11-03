from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
from datasets import load_dataset

base_model_name = "/home/fshahhosseini/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.1/snapshots/ec5deb64f2c6e6fa90c1abf74a91d5c93a9669ca"
# base_model_name =  "meta-llama/Meta-Llama-3-70B-Instruct"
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

# survey = """Large Language Models for Scientific Idea Generation:
# A Creativity-Centered Survey\\ abstract:  Scientific idea generation lies at the heart of scientific discovery and has driven human progress—whether by solving unsolved problems or proposing novel hypotheses to explain unknown phenomena. Unlike standard scientific reasoning or general
# creative generation, idea generation in science is a multi-objective and open-ended
# task, where the novelty of a contribution is as essential as its empirical soundness.
# Large language models (LLMs) have recently emerged as promising generators of
# scientific ideas, capable of producing coherent and factual outputs with surprising
# intuition and acceptable reasoning, yet their creative capacity remains inconsistent and poorly understood. This survey provides a structured synthesis of methods for LLM-driven scientific ideation, examining how different approaches balance creativity with scientific soundness. We categorize existing methods into five
# complementary families: external knowledge augmentation, prompt-based distributional steering, inference-time search, multi-agent collaboration, and parameterlevel adaptation. To interpret their contributions, we employ two complementary
# frameworks: Boden’s taxonomy of combinatorial, exploratory, and transformational creativity to characterize the level of ideas each family expected to generate,
# and Rhodes’ 4Ps framework—Person, Process, Press and Product—to locate the
# aspect or source of creativity each method emphasizes. By aligning methodological
# advances with creativity frameworks, this survey clarifies the state of the field and
# outlines key directions toward reliable, systematic, and transformative applications
# of LLMs in scientific discovery."""

# with open("/home/fshahhosseini/deepReview/docs/rollTheDice.txt", "r") as f:
#     roll = f.read()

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
# messages = [
#     {"role": "system", "content": system_prompt}, 
#     {"role": "user", "content": survey}
# ]

# prompt = tokenizer.apply_chat_template(
#     messages,
#     tokenize=False,
#     add_generation_prompt=True  # tells the model to start generating as assistant
# )
dataset = load_dataset("json", data_files={
    "train": "/home/fshahhosseini/deepReview/Review5k/train.jsonl",
    "test": "/home/fshahhosseini/deepReview/Review5k/test.jsonl"
})

for i, data in enumerate(dataset['test']):
# for i, data in enumerate([survey]):
    paper_abstract  = data["messages"][1]["content"].split("\n\n")[2]
    title = data["title"]
    print(f"Paper '{title}' Abstract :", paper_abstract)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content":paper_abstract}
            ]   
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    if i < 1:
        print("Prompt:")
        print(prompt)
        print("="*20)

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

    with open("review_output.txt", "a") as f:
        f.write(">>>>>  Mistral_7b, zeroshot\n")
        f.write(tokenizer.decode(outputs[0], skip_special_tokens=True))
        f.write("\n====================\n") 

    # with open("just_result_output.txt", "a") as f:
    #     f.write(">>>>>  Mistral_7b, zeroshot\n")
    #     f.write(tokenizer.decode(outputs[0], skip_special_tokens=True)[len(prompt):])
    #     f.write("\n====================\n")

    with open("mistral7b_inference.json", "a") as f:
        import json
        json.dump({
            "input": data["title"],
            "main_review": data["review_contexts"][0]["content"],
            "model_review": tokenizer.decode(outputs[0], skip_special_tokens=True)[len(prompt):]
        }, f)

        