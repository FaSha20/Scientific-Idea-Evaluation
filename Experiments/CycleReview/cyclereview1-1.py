import transformers
import torch
import re
from unsloth import FastLanguageModel

def process_text(text, skip_appendix=True):
    pattern = re.compile(r"Under review as a conference paper at ICLR 2024", re.IGNORECASE)
    text = pattern.sub("", text)

    pattern = re.compile(r"Published as a conference paper at ICLR 2024", re.IGNORECASE)
    text = pattern.sub("", text)
    
    if skip_appendix:
        match = re.search(r"REFERENCES", text, re.IGNORECASE)

        if match:
            # Truncate the text at "REFERENCES"
            text = text[:match.start()]

    match = re.search(r"ABSTRACT", text, re.IGNORECASE)

    if match:
        text = text[match.start():]

    return text.strip()

with open("/home/fshahhosseini/deepReview/docs/rollTheDice.txt", "r") as f:
    roll = f.read()

model_id = "/home/fshahhosseini/.cache/huggingface/hub/models--WestlakeNLP--CycleReviewer-ML-Llama-3.1-8B/snapshots/0281c67770d08fc3055e32bb90183e399a4f8d20"


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_id,
    load_in_4bit = True,        # you used 4bit before
    torch_dtype = torch.float16,
    # optionally specify max_seq_length etc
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

FastLanguageModel.for_inference(model)

tokenizer.pad_token = tokenizer.eos_token

markdown_context = roll # Your paper's context
markdown_context = process_text(markdown_context, skip_appendix=True) # We suggest to skip appendix.

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": markdown_context},
]

outputs = pipeline(
    messages,
    max_new_tokens=4096,
)
print(outputs[0]["generated_text"][-1])