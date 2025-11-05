#!/usr/bin/env python3
"""
Evaluate novelty classification (novel vs not novel) against ground truth.
Compares the predicted classification from result.json against the ground truth
'class' column in test.csv.
"""

import os
import json
import pandas as pd
import argparse
from datetime import datetime
from pathlib import Path


def load_ground_truth(test_file='data/benchmark_data/test.csv'):
    """Load ground truth novelty classifications from test CSV."""
    df = pd.read_csv(test_file)
    ground_truth = {}
    for idx, row in df.iterrows():
        ground_truth[idx + 1] = row['class']  # Ideas are 1-indexed
    return ground_truth


def load_predicted_classifications(results_dir):
    """Load predicted classifications from result.json files."""
    predictions = {}
    
    # Find all idea directories
    for idea_dir in sorted(Path(results_dir).glob('idea_*')):
        if not idea_dir.is_dir():
            continue
        
        idea_num = int(idea_dir.name.split('_')[1])
        result_file = idea_dir / 'result.json'
        
        if not result_file.exists():
            print(f"  ⚠️  Missing result.json for idea_{idea_num}")
            continue
        
        try:
            with open(result_file, 'r') as f:
                data = json.load(f)
                predictions[idea_num] = data.get('category', 'unknown')
        except Exception as e:
            print(f"  ❌ Error reading idea_{idea_num}: {e}")
            predictions[idea_num] = 'error'
    
    return predictions


def evaluate_classification(ground_truth, predictions):
    """Calculate classification metrics."""
    metrics = {
        'total': len(ground_truth),
        'correct': 0,
        'novel_tp': 0,      # True Positive: predicted novel, actually novel
        'novel_fp': 0,      # False Positive: predicted novel, actually not novel
        'novel_fn': 0,      # False Negative: predicted not novel, actually novel
        'not_novel_tp': 0,  # True Positive: predicted not novel, actually not novel
        'not_novel_fp': 0,  # False Positive: predicted not novel, actually novel
        'not_novel_fn': 0,  # False Negative: predicted novel, actually not novel
        'results': []
    }
    
    for idea_num in sorted(ground_truth.keys()):
        gt = ground_truth[idea_num]
        pred = predictions.get(idea_num, 'missing')
        
        is_correct = (gt == pred)
        metrics['correct'] += is_correct
        
        result = {
            'idea_num': idea_num,
            'ground_truth': gt,
            'predicted': pred,
            'correct': is_correct,
            'status': '✓' if is_correct else '✗'
        }
        metrics['results'].append(result)
        
        # Update confusion matrix
        if pred == 'novel':
            if gt == 'novel':
                metrics['novel_tp'] += 1
            else:
                metrics['novel_fp'] += 1
        elif pred == 'not novel':
            if gt == 'not novel':
                metrics['not_novel_tp'] += 1
            else:
                metrics['not_novel_fn'] += 1
    
    # Calculate rates
    metrics['accuracy'] = metrics['correct'] / metrics['total'] if metrics['total'] > 0 else 0
    
    # Novel classification metrics
    novel_pred_count = metrics['novel_tp'] + metrics['novel_fp']
    metrics['novel_precision'] = metrics['novel_tp'] / novel_pred_count if novel_pred_count > 0 else 0
    metrics['novel_recall'] = metrics['novel_tp'] / (metrics['novel_tp'] + metrics['novel_fn']) if (metrics['novel_tp'] + metrics['novel_fn']) > 0 else 0
    
    # Not novel classification metrics
    not_novel_pred_count = metrics['not_novel_tp'] + metrics['not_novel_fn']
    metrics['not_novel_precision'] = metrics['not_novel_tp'] / not_novel_pred_count if not_novel_pred_count > 0 else 0
    metrics['not_novel_recall'] = metrics['not_novel_tp'] / (metrics['not_novel_tp'] + metrics['not_novel_fp']) if (metrics['not_novel_tp'] + metrics['not_novel_fp']) > 0 else 0
    
    return metrics


def print_results(metrics):
    """Pretty print evaluation results."""
    print("\n" + "=" * 80)
    print("NOVELTY CLASSIFICATION EVALUATION RESULTS")
    print("=" * 80)
    
    print(f"\nOverall Metrics:")
    print(f"  Total Ideas: {metrics['total']}")
    print(f"  Correct Classifications: {metrics['correct']}/{metrics['total']} ({metrics['accuracy']*100:.1f}%)")
    
    print(f"\nConfusion Matrix:")
    print(f"  Novel (Correct):        {metrics['novel_tp']} predictions")
    print(f"  Novel (False Positive): {metrics['novel_fp']} predictions")
    print(f"  Not Novel (Correct):    {metrics['not_novel_tp']} predictions")
    print(f"  Not Novel (False Neg):  {metrics['not_novel_fn']} predictions")
    
    print(f"\nPer-Class Metrics:")
    print(f"  Novel Classification:")
    print(f"    Precision: {metrics['novel_precision']:.3f} (of novel predictions, how many were correct)")
    print(f"    Recall:    {metrics['novel_recall']:.3f} (of actual novels, how many we found)")
    print(f"  Not Novel Classification:")
    print(f"    Precision: {metrics['not_novel_precision']:.3f}")
    print(f"    Recall:    {metrics['not_novel_recall']:.3f}")
    
    print(f"\nDetailed Results:")
    print(f"{'Idea':<6} {'GT':<12} {'Predicted':<12} {'Status':<6}")
    print("-" * 40)
    
    for result in metrics['results']:
        status = "✓ CORRECT" if result['correct'] else "✗ WRONG"
        print(f"{result['idea_num']:<6} {result['ground_truth']:<12} {result['predicted']:<12} {status:<6}")
    
    # Show wrong predictions
    wrong = [r for r in metrics['results'] if not r['correct']]
    if wrong:
        print(f"\n{len(wrong)} Misclassifications:")
        for result in wrong:
            print(f"  Idea {result['idea_num']:2d}: Expected '{result['ground_truth']}' but got '{result['predicted']}'")
    
    print("\n" + "=" * 80)


def save_results(metrics, results_dir):
    """Save evaluation results to JSON."""
    report_file = Path(results_dir) / 'novelty_classification_report.json'
    
    # Convert results for JSON serialization
    results_json = {
        'timestamp': datetime.now().isoformat(),
        'total': metrics['total'],
        'correct': metrics['correct'],
        'accuracy': metrics['accuracy'],
        'confusion_matrix': {
            'novel_tp': metrics['novel_tp'],
            'novel_fp': metrics['novel_fp'],
            'not_novel_tp': metrics['not_novel_tp'],
            'not_novel_fn': metrics['not_novel_fn'],
        },
        'per_class_metrics': {
            'novel': {
                'precision': metrics['novel_precision'],
                'recall': metrics['novel_recall'],
            },
            'not_novel': {
                'precision': metrics['not_novel_precision'],
                'recall': metrics['not_novel_recall'],
            }
        },
        'detailed_results': metrics['results']
    }
    
    with open(report_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n✓ Results saved to: {report_file}")


async def main():
    parser = argparse.ArgumentParser(
        description='Evaluate novelty classification (novel vs not novel) against ground truth'
    )
    parser.add_argument(
        '--results_dir',
        default='results/benchmark/Nov.03-15:31',
        help='Directory containing benchmark results'
    )
    parser.add_argument(
        '--test_file',
        default='data/benchmark_data/test.csv',
        help='Path to test CSV with ground truth classifications'
    )
    
    args = parser.parse_args()
    
    # Check if results directory exists
    if not os.path.exists(args.results_dir):
        print(f"❌ Results directory not found: {args.results_dir}")
        return
    
    if not os.path.exists(args.test_file):
        print(f"❌ Test file not found: {args.test_file}")
        return
    
    print(f"Loading ground truth from: {args.test_file}")
    ground_truth = load_ground_truth(args.test_file)
    print(f"✓ Loaded ground truth for {len(ground_truth)} ideas")
    
    print(f"\nLoading predictions from: {args.results_dir}")
    predictions = load_predicted_classifications(args.results_dir)
    print(f"✓ Loaded predictions for {len(predictions)} ideas")
    
    # Evaluate
    print(f"\nEvaluating classifications...")
    metrics = evaluate_classification(ground_truth, predictions)
    
    # Print results
    print_results(metrics)
    
    # Save results
    save_results(metrics, args.results_dir)


if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
