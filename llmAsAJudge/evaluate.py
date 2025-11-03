import pandas as pd
import numpy as np
from utils import plot_results

def evaluate(res_file):
  # Load your data
  df = pd.read_csv(res_file)  # Replace with your actual file path
  print("# total size: ", len(df))
  # Define the criteria and corresponding new LLM column names
  criteria_mappings = {
      "Correctness": "Correctness (LLM)",
      "Technical Novelty": "Technical Novelty And Significance (LLM)",
      "Empirical Novelty": "Empirical Novelty And Significance (LLM)",
      "Recommendations": "Recommendation (LLM)",
      # "Confidences": "Confidence (LLM)",
  }

  results = []

  for crit, llm_col in criteria_mappings.items():
      gt_col = f"{crit} (GT)"
      if gt_col not in df.columns or llm_col not in df.columns:
          print(f"Skipping {crit}: missing columns.")
          continue

      gt_scores = df[gt_col]
      llm_scores = df[llm_col]

      # Convert non-numeric LLM values to numeric if needed (e.g., string labels)
      try:
          gt_scores = pd.to_numeric(gt_scores, errors='coerce')
          llm_scores = pd.to_numeric(llm_scores, errors='coerce')
      except Exception as e:
          print(f"Error converting {crit} columns to numeric: {e}")
          continue

      # Compute metrics
      mean_abs_diff = (llm_scores - gt_scores).abs().mean()
      within_1_point = ((llm_scores - gt_scores).abs() <= 1).mean()
      correlation = gt_scores.corr(llm_scores)

      results.append({
          "Criterion": crit,
          "Mean_GT": gt_scores.mean(),
          "Mean_LLM": llm_scores.mean(),
          "Mean_Abs_Diff": mean_abs_diff,
          "Within_1_Point_Accuracy": within_1_point,
          "Correlation": correlation
      })

  # Convert results to DataFrame
  alignment_df = pd.DataFrame(results)
  # print(alignment_df)
  plot_results(alignment_df)
  return alignment_df


