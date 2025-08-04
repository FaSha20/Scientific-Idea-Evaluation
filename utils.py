import openai
import csv
import re


client = openai.OpenAI(
    api_key="AIzaSyBpizwBkvyHbLLhLrbRurRNwLnt1BR_r-c",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
LLM_API_MODEL = "gemini-2.0-flash-lite"

def get_gemini_api_response(prompt: str) -> str:
    resp = client.chat.completions.create(
        model=LLM_API_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=2048
    )
    return resp.choices[0].message.content


import matplotlib.pyplot as plt
import numpy as np

def plot_results(alignment_df):
    criteria = alignment_df['Criterion']
    x = np.arange(len(criteria))
    colors = ['#4C72B0', '#55A868', '#C44E52']
    metrics_to_plot = ['Mean_Abs_Diff', 'Within_1_Point_Accuracy', 'Correlation']
    titles = [
        "Mean Absolute Difference (Lower is Better)",
        "Within 1-Point Accuracy (Higher is Better)",
        "Pearson Correlation (Higher is Better)"
    ]

    # Create one figure with 3 subplots in a row
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))  # 1 row, 3 columns

    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        ax.bar(x, alignment_df[metric], color=colors[i])
        ax.set_title(titles[i])
        ax.set_xlabel("Criterion")
        ax.set_ylabel(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(criteria, rotation=45, ha='right')
        ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

def put_in_structure(results, contain_review=True):
  related_works = []
  for i, r in results.iterrows():
    res = f"* Title: {r['Paper Title']}\n* Abstract: {r['Abstract']}\n"
    if contain_review:
      i = 0
      ps = r['Paper Summary'].split('|||')[i].strip().replace("\n", " ")
      sw = r['Strength and Weaknesses'].split('|||')[i].strip().replace("\n", " ")
      cq = r['Clarity, Quality, Novelty, and Reproducibility'].split('|||')[i].strip().replace("\n", " ")
      review_text = r['Review Texts'].split('|||')[i].strip().replace("\n", " ")
      recom = r['Recommendations'].split('|')[i].strip().replace("\n", " ")
      conf = r['Confidences'].split('|')[i].strip().replace("\n", " ")
      corr = r['Correctness'].split('|')[i].strip().replace("\n", " ")
      tech = r['Technical Novelty'].split('|')[i].strip().replace("\n", " ")
      emp = r['Empirical Novelty'].split('|')[i].strip().replace("\n", " ")
      res += f"* Summary Of The Paper: {ps}\n* Strength and Weaknesses: {sw}\n* Clarity, Quality, Novelty, and Reproducibility: {cq}\n* Summary of The Review: {review_text}\n* Recommendation: {recom}\n* Confidence: {conf}\n* Correctnes: {corr}\n* Technical Novelty And Significance: {tech}\n* Empirical Novelty And Significance: {emp}"
    related_works.append(res)
  return '\n---------------\n'.join(related_works)

from tqdm import tqdm
import re

def extract_gt(paper):
  out_row = {'Paper Title': paper['Paper Title']}
  score_fields = [
    'Recommendations',
    'Confidences',
    'Correctness',
    'Technical Novelty',
    'Empirical Novelty'
  ]
  for field in score_fields:
    raw_text = paper.get(field, '')
    raw_text = raw_text.replace("Not applicable", "1: No empirical value")
    numbers = [int(m.group(1)) for m in re.finditer(r"\b(\d+):", raw_text)]
    gt_score = round(sum(numbers) / len(numbers), 2) if numbers else ''
    out_row[f"{field} (GT)"] = gt_score
  return out_row

def extract_llm_answer(llm_answer, out_directory):
  score_fields = ['Recommendation','Confidence','Correctness','Technical Novelty And Significance','Empirical Novelty And Significance','Brife Review On Previous Related Work','Strengths and Weaknesses','Clarity, Quality, Novelty And Reproducibility','Summary Of The Review']
  for i, field in enumerate(score_fields):
    pattern_digit = rf"\*\*{re.escape(field)}\*\*:\s*(\d)"
    pattern_str = rf"\*\*{re.escape(field)}\*\*:\s*(.*?)(?=\n\*\*|$)"
    if re.search(pattern_digit, llm_answer):
      match = re.search(pattern_digit, llm_answer)
      out_directory[f"{score_fields[i]} (LLM)"] = int(match.group(1))
    else:
      match = re.search(pattern_str, llm_answer, re.DOTALL)
      out_directory[f"{score_fields[i]} (LLM)"] = match.group(1).strip() if match else ''
  return out_directory


import pandas as pd
from itertools import product
import jellyfish

def jaccard_similarity(list1, list2):
    set1, set2 = set(list1), set(list2)
    if not set1 and not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)

def fuzzy_jaccard(list1, list2, threshold=0.8):
    if not list1 and not list2:
        return 1.0
    # Find all fuzzy matches above threshold
    matches = set()
    for a, b in product(list1, list2):
        # Using Jaro-Winkler distance (other options: levenshtein, damerau_levenshtein)
        similarity = jellyfish.jaro_winkler_similarity(a.lower(), b.lower())
        if similarity >= threshold:
            matches.add((a, b))
    union_size = len(set(list1).union(set(list2)))
    intersection_size = len(matches) / 2 if matches else 0
    return intersection_size / union_size if union_size != 0 else 0

def find_related_works(query_keywords, k, data):
  data['jaccard'] = data["forum_keywords"].apply(lambda kws: fuzzy_jaccard(kws, query_keywords))
  result = data[data['jaccard'] > 0].sort_values(by='jaccard', ascending=False)
  return result[:k]


