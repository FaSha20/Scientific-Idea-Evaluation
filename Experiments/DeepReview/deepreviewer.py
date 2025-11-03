# # Import necessary libraries
# import json
# import torch
# from ai_researcher import DeepReviewer


# # Initialize DeepReviewer with the 14B parameter model
# # You can choose "7B" or "14B" depending on available computational resources
# reviewer = DeepReviewer(model_size="7B")

# # Load a paper from a JSON file
# with open('generated_paper.json', 'r', encoding='utf-8') as f:
#     papers = json.load(f)

# # Generate a deep review in Standard Mode with 4 reviewers
# # DeepReviewer includes literature queries, multi-reviewer discussion, weakness verification
# standard_review = reviewer.evaluate(
#     paper_context=[paper['latex'] for paper in papers],
#     mode="Standard Mode",
#     reviewer_num=4
# )

# # Access different stages of the DeepReviewer process
# print("NOVELTY VERIFICATION:")
# print("=" * 50)
# print(standard_review[0]['novelty_verification'][:200] + "...")

# print("\nMULTI-DIMENSIONAL REVIEW:")
# print("=" * 50)
# print(standard_review[0]['multi_dimensional_review'][:200] + "...")

# print("\nRELIABILITY VERIFICATION:")
# print("=" * 50)
# print(standard_review[0]['reliability_verification'][:200] + "...")

# print("\nFINAL META REVIEW:")
# print("=" * 50)
# print(standard_review[0]['meta_review'])



from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
from datasets import load_dataset
import json
import re
from transformers import BitsAndBytesConfig

base_model_name = "/home/fshahhosseini/.cache/huggingface/hub/models--WestlakeNLP--DeepReviewer-7B/snapshots/cc31e8d72f62ad24c46f9a255f0cec31f18e8949"

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    base_model_name, 
    local_files_only=True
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
    local_files_only=True,
    quantization_config=bnb_config
)

# system_prompt = """You are an expert academic reviewer tasked with providing a thorough and balanced evaluation of research papers. For each paper submitted, conduct a comprehensive review addressing the following aspects:
# 1. Summary: Briefly outline main points and objectives.
# 2. Soundness: Briefly assess methodology and logical consistency.
# 3. Presentation: Briefly evaluate clarity, organization, and visual aids.
# 4. Contribution: Briefly analyze significance and novelty in the field.
# 5. Strengths: Briefly identify the paper's strongest aspects.
# 6. Weaknesses: Briefly point out areas for improvement.
# 7. Questions: Briefly pose questions for the authors.
# 8. Rating: Score 1-10, justify your rating.
# 9. Meta Review: (Accept/Reject) Provide overall assessment and recommendation.

# Maintain objectivity and provide specific examples from the paper to support your evaluation. 
# Return your response in **exactly** this structured format, using the numbered sections and **only** inside the following markers:

# <REVIEW_OUTPUT>
# [Your structured review here]
# </REVIEW_OUTPUT>

# """

system_prompt = """You are an expert academic reviewer tasked with providing a thorough, structured, and balanced evaluation of research papers. 
Your review must strictly follow the format and use the exact section numbers below.

For each paper, address the following aspects in detail:

1. **Summary**: Briefly outline the paper's main points, objectives, and contributions.
2. **Soundness (1–4)**: Evaluate the methodology and logical consistency.
   - (1) Poor: Major methodological flaws or unsound reasoning.
   - (2) Fair: Some weaknesses but partially sound.
   - (3) Good: Generally sound with minor issues.
   - (4) Excellent: Fully sound and rigorous.
3. **Presentation (1–4)**: Assess clarity, organization, and use of visuals.
   - (1) Poor: Hard to follow or poorly written.
   - (2) Fair: Understandable but unpolished.
   - (3) Good: Clear and well-structured.
   - (4) Excellent: Highly polished and professional.
4. **Contribution (1–4)**: Evaluate the paper’s novelty and significance.
   - (1) Poor: Minimal or unclear contribution.
   - (2) Fair: Incremental improvement.
   - (3) Good: Notable contribution.
   - (4) Excellent: Major, field-advancing contribution.
5. **Strengths**: Identify and briefly describe the paper’s strongest aspects.
6. **Weaknesses**: Point out the main limitations or areas for improvement.
7. **Questions**: Pose specific questions or clarifications for the authors.
8. **Overall Rating (1–10)**: Provide an overall assessment.
   - (1–2) Strong Reject
   - (3–4) Reject
   - (5–6) Marginally Below/Above Acceptance
   - (7–8) Accept
   - (9–10) Strong Accept
   Justify your chosen rating clearly.
9. **Confidence (2–5)**: Indicate your confidence level.
   - (2) Low confidence
   - (3) Medium confidence
   - (4) High confidence
   - (5) Expert-level confidence
10. **Meta Review (Accept/Reject)**: Provide an overall summary and final recommendation.

Maintain objectivity, use specific examples from the paper, and **only** produce your response in the following structured format:

<REVIEW_OUTPUT>
1. Summary: ...
2. Soundness (1–4): ...
3. Presentation (1–4): ...
4. Contribution (1–4): ...
5. Strengths: ...
6. Weaknesses: ...
7. Questions: ...
8. Overall Rating (1–10): ...
9. Confidence (2–5): ...
10. Meta Review (Accept/Reject): ...
</REVIEW_OUTPUT>
"""

system_prompt_fast = """You are an expert academic reviewer tasked with providing 
a thorough and balanced evaluation of research papers. Your thinking mode is 
Fast Mode. In this mode, you should quickly provide the review results.
Return your response in **only** inside the following markers:

<REVIEW_OUTPUT>
[Your structured review here]
</REVIEW_OUTPUT>"""

dataset = load_dataset("json", data_files={
    "train": "/home/fshahhosseini/ScientificIdeaEvaluation/ReviewDatasets/Review5k/train.jsonl",
    "test": "/home/fshahhosseini/ScientificIdeaEvaluation/ReviewDatasets/Review5k/test.jsonl"
})

# from vllm import LLM, SamplingParams

# llm = LLM(
#     model=base_model_name,
#     tokenizer=base_model_name,
#     dtype="float16",     # or "bfloat16"
#     tensor_parallel_size=1,  # number of GPUs
#     trust_remote_code=True,
# )
# sampling_params = SamplingParams(
#     temperature=0.7,
#     top_p=0.9,
#     max_tokens=2500
# )
for i, data in enumerate(dataset['test']):
    # if i <= 22:
    #     conintue
    paper_abstract  = data["messages"][1]["content"].split("\n\n")[2]
    title = data["title"]
    print(f"Paper '{title}' Abstract :", paper_abstract)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content":paper_abstract}
            ]   
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    # outputs = llm.generate([prompt], sampling_params)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2600,   # adjust for desired length
            temperature=0.7,      # creativity control
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # matches = re.findall(r"<REVIEW_OUTPUT>(.*?)</REVIEW_OUTPUT>", response, re.DOTALL)
    # match = re.search(r"<\uff5cUser\uff5c>(.*)", response)
    try:
        match = response.split("<\uff5cUser\uff5c>")
        review_text = match[-1]
    except:
        review_text = response

    with open("/home/fshahhosseini/ScientificIdeaEvaluation/Outputs/review_output.txt", "a") as f:
        f.write(">>>>>  Deepreview7b_inference\n")
        f.write(i)
        f.write(response)
        f.write("\n====================\n") 

    with open("/home/fshahhosseini/ScientificIdeaEvaluation/Outputs/deepreview7b_inference.json", "a") as f:
        json.dump({
            "index": i,
            "input": data["title"],
            "main_review": data["review_contexts"][0]["content"],
            "model_review": review_text,
        }, f)

        