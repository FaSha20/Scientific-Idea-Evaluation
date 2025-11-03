from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
from datasets import load_dataset
import json
import re
from transformers import BitsAndBytesConfig

# base_model_name = "/home/fshahhosseini/.cache/huggingface/hub/models--WestlakeNLP--CycleReviewer-ML-Llama-3.1-8B/snapshots/0281c67770d08fc3055e32bb90183e399a4f8d20"
base_model_name = "WestlakeNLP/CycleReviewer-ML-Llama-3.1-8B"

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    base_model_name, 
    # local_files_only=True
    )
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,            # enable 4-bit loading
    bnb_4bit_use_double_quant=True,  # optional: better accuracy
    bnb_4bit_quant_type="nf4",       # or "fp4" depending on your model
    bnb_4bit_compute_dtype=torch.float16  # computations in float16
)

# Base model (load to GPU)
model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    device_map="auto",             # automatically uses your 4090
    dtype=torch.float16,
    # local_files_only=True,
    quantization_config=bnb_config,
)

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

Maintain objectivity and provide specific examples from the paper to support your evaluation. 
Return your response in **exactly** this structured format, using the numbered sections and **only** inside the following markers:

<REVIEW_OUTPUT>
[Your structured review here]
</REVIEW_OUTPUT>

"""

dataset = load_dataset("json", data_files={
    "train": "/home/fshahhosseini/ScientificIdeaEvaluation/ReviewDatasets/Review5k/train.jsonl",
    "test": "/home/fshahhosseini/ScientificIdeaEvaluation/ReviewDatasets/Review5k/test.jsonl"
})

for i, data in enumerate(dataset['test']):
    # if i > 1:
    #     break
    paper_abstract  = data["messages"][1]["content"].split("\n\n")[2]
    title = data["title"]
    print(f"Paper '{title}' Abstract :", paper_abstract)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content":paper_abstract}
            ]   
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2500,   # adjust for desired length
            temperature=0.7,      # creativity control
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    matches = re.findall(r"<REVIEW_OUTPUT>(.*?)</REVIEW_OUTPUT>", response, re.DOTALL)
    if len(matches) >= 2:
        review_text = matches[1].strip()
    else:
        review_text = response

    with open("/home/fshahhosseini/ScientificIdeaEvaluation/Outputs/review_output.txt", "a") as f:
        f.write(">>>>>  Cyclereview8b_inference\n")
        f.write(response)
        f.write("\n====================\n") 

    with open("/home/fshahhosseini/ScientificIdeaEvaluation/Outputs/cyclereview8b_inference.json", "a") as f:
        json.dump({
            "index": i,
            "input": data["title"],
            "main_review": data["review_contexts"][0]["content"],
            "model_review": review_text,
        }, f)

        