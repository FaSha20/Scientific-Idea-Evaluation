import asyncio
import os
import csv
import json
from datetime import datetime
from noveltychecker.utils.load_env import load_env
from main import get_result

load_env()

def load_test_csv(csv_path):
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows

def get_ground_truth_papers(row):
    papers = []
    for i in range(10):
        title_key = f"paper{i}_title"
        if title_key in row and row[title_key]:
            papers.append(row[title_key].lower().strip())
    return papers

def get_ground_truth_class(row):
    # Look for novelty classification in various possible column names
    for col in ["class", "novelty_class", "classification", "label"]:
        if col in row and row[col]:
            return row[col].lower().strip()
    return "unknown"

def normalize_title(title):
    """Normalize title for comparison: lowercase, strip, remove extra spaces"""
    import re
    # Convert to lowercase and strip whitespace
    normalized = title.lower().strip()
    # Remove extra spaces
    normalized = re.sub(r'\s+', ' ', normalized)
    # Remove special characters but keep alphanumeric and basic punctuation
    # This helps handle slight variations in formatting
    return normalized

def match_papers(retrieved_papers, ground_truth_papers):
    """Count how many retrieved papers match ground truth"""
    # Normalize ground truth papers
    gt_normalized = [normalize_title(t) for t in ground_truth_papers]
    
    # Handle both dict and object formats
    retrieved_titles = []
    retrieved_normalized = []
    for p in retrieved_papers[:10]:
        if isinstance(p, dict):
            title = p.get("title", "")
        else:
            # Handle pandas Series or other objects
            try:
                title = getattr(p, "title", "")
            except:
                title = ""
        if title:
            retrieved_titles.append(title)
            retrieved_normalized.append(normalize_title(title))
    
    # Debug: Show first few titles for comparison
    print(f"    Ground truth (first 3, normalized):")
    for i, (orig, norm) in enumerate(zip(ground_truth_papers[:3], gt_normalized[:3])):
        print(f"      [{i}] {norm}")
    print(f"    Retrieved (first 3, normalized):")
    for i, (orig, norm) in enumerate(zip(retrieved_titles[:3], retrieved_normalized[:3])):
        print(f"      [{i}] {norm}")
    
    # Find matches
    matched_indices = []
    for i, rt in enumerate(retrieved_normalized):
        if rt in gt_normalized:
            matched_indices.append(i)
    
    matches = len(matched_indices)
    recall = matches / len(ground_truth_papers) if ground_truth_papers else 0
    precision = matches / len(retrieved_titles) if retrieved_titles else 0
    
    # Debug output - show which papers matched
    if matches > 0:
        print(f"    ✓ Found {matches} matching papers:")
        for idx in matched_indices:
            print(f"      - {retrieved_titles[idx]}")
    else:
        print(f"    ✗ No matching papers found")
    
    return recall, precision, matches

def get_predicted_novelty_class(result_json_path):
    """Extract predicted novelty classification from result.json"""
    try:
        if not os.path.exists(result_json_path):
            return "unknown"
        
        with open(result_json_path, 'r') as f:
            result = json.load(f)
        
        # Look for novelty classification in various possible locations
        if "novelty_classification" in result:
            return result["novelty_classification"].lower().strip()
        elif "classification" in result:
            return result["classification"].lower().strip()
        elif "novelty_class" in result:
            return result["novelty_class"].lower().strip()
        else:
            return "unknown"
    except:
        return "unknown"

async def evaluate_idea(idea, gt_papers, gt_class, idx, total, base_save_path):
    try:
        idea_save_path = f"{base_save_path}/idea_{idx}"
        result = await get_result(idea, paperIds="", use_retrieval=True, ablation=False, save_path=idea_save_path)
        
        retrieved_papers = []
        predicted_class = "unknown"
        
        # Load the most_relevant_papers.csv file that contains the top papers
        most_relevant_path = f"results/{idea_save_path}/idea-novelty-checker/most_relevant_papers.csv"
        
        if os.path.exists(most_relevant_path):
            import pandas as pd
            df = pd.read_csv(most_relevant_path)
            # Take top 10 papers
            top_10 = df.head(10)
            
            for _, row in top_10.iterrows():
                retrieved_papers.append({
                    "title": row.get("title", ""),
                    "paperId": row.get("paperId", ""),
                    "corpusId": row.get("corpusId", "")
                })
            
            print(f"  ✓ Loaded {len(retrieved_papers)} papers from most_relevant_papers.csv")
        else:
            print(f"  ✗ File not found: {most_relevant_path}")
        
        # Get predicted novelty classification
        result_json_path = f"results/{idea_save_path}/result.json"
        predicted_class = get_predicted_novelty_class(result_json_path)
        
        recall, precision, matches = match_papers(retrieved_papers, gt_papers)
        
        # Check if classification matches
        class_correct = predicted_class == gt_class
        
        return {
            "status": "success",
            "recall": recall,
            "precision": precision,
            "matches": matches,
            "total_retrieved": len(retrieved_papers),
            "total_ground_truth": len(gt_papers),
            "gt_class": gt_class,
            "predicted_class": predicted_class,
            "class_correct": class_correct
        }
    except Exception as e:
        import traceback
        print(f"  ✗ Error: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc()
        }

async def benchmark(test_file="data/benchmark_data/test.csv", max_ideas=None):
    print("=" * 80)
    print(f"BENCHMARK EVALUATION - {test_file}")
    print("=" * 80)
    print()
    
    # Collect configuration for this run
    config = {
        "timestamp": datetime.now().isoformat(),
        "test_file": test_file,
        "max_ideas_requested": max_ideas,
        "environment": {
            "DEFAULT_MODEL": os.getenv("DEFAULT_MODEL", "unknown"),
            "QUERY_RETRIEVAL_METHOD": os.getenv("QUERY_RETRIEVAL_METHOD", "unknown"),
            "DEFAULT_TEMPERATURE": os.getenv("DEFAULT_TEMPERATURE", "0"),
            "BENCHMARK_DELAY_SECS": float(os.getenv("BENCHMARK_DELAY_SECS", "2")),
            "PYTHON_ENV": os.getenv("CONDA_DEFAULT_ENV", os.getenv("VIRTUAL_ENV", "unknown"))
        }
    }
    
    # Load test data
    test_data = load_test_csv(test_file)
    
    # Limit number of ideas if specified
    if max_ideas:
        test_data = test_data[:max_ideas]
        print(f"Loaded {len(test_data)} test ideas (limited to {max_ideas})")
    else:
        print(f"Loaded {len(test_data)} test ideas")
    print()
    
    # Update config with actual number of ideas to evaluate
    config["test_data"] = {
        "total_ideas": len(test_data),
        "total_ground_truth_papers_per_idea": 10,
        "test_file_path": os.path.abspath(test_file)
    }
    
    # Print configuration
    print("Configuration for this run:")
    print(f"  Model: {config['environment']['DEFAULT_MODEL']}")
    print(f"  Retrieval Method: {config['environment']['QUERY_RETRIEVAL_METHOD']}")
    print(f"  Delay between ideas: {config['environment']['BENCHMARK_DELAY_SECS']}s")
    print()
    
    
    timestamp = datetime.now().strftime("%b.%d-%H:%M")
    base_save_path = f"benchmark/{timestamp}"
    os.makedirs(f"results/{base_save_path}", exist_ok=True)
    
    results = []
    
    # Evaluate each idea
    for idx, row in enumerate(test_data, 1):
        idea = row.get("idea", "")
        gt_papers = get_ground_truth_papers(row)
        gt_class = get_ground_truth_class(row)
        
        print(f"[{idx}/{len(test_data)}] Evaluating: {idea[:70]}...")
        
        result = await evaluate_idea(idea, gt_papers, gt_class, idx, len(test_data), base_save_path)
        results.append(result)

        # Pace requests between idea evaluations to avoid hitting API rate limits.
        # Configurable via BENCHMARK_DELAY_SECS environment variable (default 2 seconds).
        try:
            delay_secs = float(os.getenv("BENCHMARK_DELAY_SECS", "2"))
        except Exception:
            delay_secs = 2.0

        if delay_secs and delay_secs > 0:
            print(f"  Waiting {delay_secs}s before next idea to avoid rate limits...")
            await asyncio.sleep(delay_secs)
    
    print()
    print("=" * 80)
    print("RESULTS - PAPER RETRIEVAL EVALUATION")
    print("=" * 80)
    
    # Calculate metrics
    successful = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "error"]
    
    print(f"\nEvaluation: {len(successful)}/{len(test_data)} successful, {len(failed)} failed")
    
    if successful:
        recalls = [r["recall"] for r in successful]
        precisions = [r["precision"] for r in successful]
        matches_list = [r["matches"] for r in successful]
        
        avg_recall = sum(recalls) / len(recalls)
        avg_precision = sum(precisions) / len(precisions)
        total_matches = sum(matches_list)
        
        print(f"\nPaper Retrieval Metrics (Top 10):")
        print(f"  Average Recall:    {avg_recall:.2%}")
        print(f"  Average Precision: {avg_precision:.2%}")
        print(f"  Total Matches:     {total_matches}")
        print(f"\nRecall Distribution:")
        print(f"  Min:  {min(recalls):.2%}")
        print(f"  Max:  {max(recalls):.2%}")
        print(f"  Mean: {avg_recall:.2%}")
        
        print(f"\nPrecision Distribution:")
        print(f"  Min:  {min(precisions):.2%}")
        print(f"  Max:  {max(precisions):.2%}")
        print(f"  Mean: {avg_precision:.2%}")
        
        # Save detailed results
        with open(f"results/{base_save_path}/retrieval_report.json", 'w') as f:
            json.dump({
                "config": config,
                "total": len(test_data),
                "successful": len(successful),
                "failed": len(failed),
                "metrics": {
                    "recall_avg": avg_recall,
                    "recall_min": min(recalls),
                    "recall_max": max(recalls),
                    "precision_avg": avg_precision,
                    "precision_min": min(precisions),
                    "precision_max": max(precisions),
                    "total_matches": total_matches
                },
                "results": results
            }, f, indent=2)
        
        print(f"\nDetailed results saved to: results/{base_save_path}/retrieval_report.json")
    
    # ============================================================================
    # NOVELTY CLASSIFICATION EVALUATION
    # ============================================================================
    print("\n" + "=" * 80)
    print("RESULTS - NOVELTY CLASSIFICATION EVALUATION")
    print("=" * 80)
    
    # Filter results that have classification info
    results_with_class = [r for r in results if r.get("status") == "success" and "class_correct" in r]
    
    if results_with_class:
        correct_predictions = sum(1 for r in results_with_class if r["class_correct"])
        total_class_evals = len(results_with_class)
        accuracy = correct_predictions / total_class_evals if total_class_evals > 0 else 0
        
        print(f"\nNovelty Classification Metrics:")
        print(f"  Accuracy: {correct_predictions}/{total_class_evals} = {accuracy:.2%}")
        
        # Show breakdown by class
        classes = {}
        for r in results_with_class:
            gt_class = r.get("gt_class", "unknown")
            if gt_class not in classes:
                classes[gt_class] = {"total": 0, "correct": 0}
            classes[gt_class]["total"] += 1
            if r["class_correct"]:
                classes[gt_class]["correct"] += 1
        
        print(f"\nBreakdown by novelty class:")
        for class_name in sorted(classes.keys()):
            stats = classes[class_name]
            class_acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
            print(f"  {class_name:15s}: {stats['correct']}/{stats['total']} = {class_acc:.2%}")
        
        # Show misclassifications
        misclassified = [r for r in results_with_class if not r["class_correct"]]
        if misclassified:
            print(f"\nMisclassifications ({len(misclassified)}):")
            for i, r in enumerate(misclassified[:5], 1):  # Show first 5
                print(f"  [{i}] GT: {r.get('gt_class', 'unknown'):10s} → Pred: {r.get('predicted_class', 'unknown'):10s}")
            if len(misclassified) > 5:
                print(f"  ... and {len(misclassified) - 5} more")
        
        # Save classification results
        with open(f"results/{base_save_path}/novelty_classification_report.json", 'w') as f:
            json.dump({
                "total": total_class_evals,
                "correct": correct_predictions,
                "accuracy": accuracy,
                "breakdown_by_class": classes,
                "misclassifications": [
                    {
                        "gt_class": r.get("gt_class"),
                        "predicted_class": r.get("predicted_class")
                    }
                    for r in misclassified
                ]
            }, f, indent=2)
        
        print(f"\nNovelty classification results saved to: results/{base_save_path}/novelty_classification_report.json")
    else:
        print("\n⚠ No classification data available for evaluation")
    
    # Save configuration separately for easy reference
    with open(f"results/{base_save_path}/benchmark_config.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Configuration saved to: results/{base_save_path}/benchmark_config.json")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark paper retrieval quality")
    parser.add_argument("--test_file", type=str, default="data/benchmark_data/test.csv", help="Path to test CSV file")
    parser.add_argument("--max_ideas", type=int, default=None, help="Maximum number of ideas to evaluate (for testing)")
    args = parser.parse_args()
    
    asyncio.run(benchmark(test_file=args.test_file, max_ideas=args.max_ideas))
