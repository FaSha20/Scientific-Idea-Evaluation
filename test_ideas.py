import asyncio
import os
import json
from datetime import datetime
from noveltychecker.utils.load_env import load_env
from main import get_result

load_env()

print("=" * 80)
print("CONFIGURATION")
print("=" * 80)
config_keys = [
    "QUERY_RETRIEVAL_METHOD",
    "RANKGPT_VARIANT",
    "RANKGPT_MODEL",
    "NOVELTY_CHECK_PROMPT",
    "NOVELTY_CHECK_EXAMPLES",
    "NOVELTY_CHECK_MODEL",
    "DEFAULT_MODEL",
    "NOVELTY_CHECK_TOPkPapers",
]
for key in config_keys:
    value = os.getenv(key, "NOT SET")
    print(f"  {key}: {value}")
print("=" * 80)
print()

ideas = [
    "Using reinforcement learning for optimizing neural network architectures.",
    # Add more ideas here
]

timestamp = datetime.now().strftime("%b.%d-%H:%M")
base_save_path = f"MyTestResults/{timestamp}"

print(f"Saving results to: results/{base_save_path}/")
print()

for i, idea in enumerate(ideas, 1):
    print(f"\n{'=' * 80}")
    print(f"IDEA {i}: {idea[:60]}...")
    print(f"{'=' * 80}")
    
    # Ensure the results directory exists
    os.makedirs(f"results/{base_save_path}", exist_ok=True)
    os.makedirs(f"results/{base_save_path}/idea-novelty-checker", exist_ok=True)
    
    try:
        result = asyncio.run(
            get_result(idea, paperIds="", use_retrieval=True, ablation=False, save_path=base_save_path)
        )
        
        # Extract and display key results
        if result and "output" in result and "idea-novelty-checker" in result["output"]:
            output = result["output"]["idea-novelty-checker"]
            if "novelty_score" in output:
                print(f"\n✓ Novelty Score: {output['novelty_score']}")
            print(f"✓ Results saved to results/{base_save_path}/")
        else:
            print(f"✓ Results saved to results/{base_save_path}/")
            
    except Exception as e:
        print(f"✗ Error: {type(e).__name__}: {e}")

print(f"\n{'=' * 80}")
print(f"All tests completed.")
print(f"Results location: results/{base_save_path}/")
print(f"{'=' * 80}")