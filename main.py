import json
import os
import asyncio
import warnings
import argparse
from noveltychecker.utils.load_env import load_env
from noveltychecker.models.idea_novelty_checker.pipeline import run_ideanoveltychecker
from noveltychecker.utils.s2_api import get_paper_data
import pandas as pd

warnings.filterwarnings("ignore")


async def get_result(idea, paperIds, use_retrieval, ablation, save_path):
    base_path = f"results/{save_path}"
    ideanoveltychecker_path = f"{base_path}/idea-novelty-checker/metadata.json"
    result_path = f"{base_path}/result.json"

    output = {"idea": idea, "paperIds": paperIds, "output": {}}

    def load_json(file_path):
        try:
            with open(file_path, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    paper_list = [i.strip() for i in paperIds.split(",")] if paperIds else []

    if paper_list and os.getenv("S2_API_KEY"):
        input_papers = await get_paper_data(paper_list, id_type="paper_id", batch_wise=True)
        input_papers = pd.DataFrame(input_papers)
    else:
        input_papers = pd.DataFrame()  # Empty DataFrame if no papers or no key

    # Run idea novelty checker and save outputs/trace
    if not os.path.exists(ideanoveltychecker_path):
        ideanc_output = await run_ideanoveltychecker(
            idea,
            use_retrieval=use_retrieval,
            input_papers=input_papers,
            ablation=ablation,
        )
        output["output"]["idea-novelty-checker"] = ideanc_output["output"]
        
        # Create compact results.json with only essential info
        compact_output = {
            "idea": idea,
            "papers": []
        }
        
        # Extract novelty evaluation results
        default_output = ideanc_output["output"].get("default", {})
        if default_output:
            compact_output["category"] = default_output.get("category")
            compact_output["review"] = default_output.get("review")
        
        # Extract top 10 papers from most_relevant_papers
        most_relevant = ideanc_output["trace"]["most_relevant_papers"]
        if isinstance(most_relevant, pd.DataFrame):
            # Take top 10, keep original order (already ranked by RankGPT)
            top_papers = most_relevant.head(10)
            
            for _, paper in top_papers.iterrows():
                paper_compact = {
                    "corpusId": paper.get("corpusId"),
                    "paperId": paper.get("paperId"),
                    "title": paper.get("title"),
                    "abstract": paper.get("abstract"),
                    "openAccessPdf": paper.get("openAccessPdf"),
                }
                
                # Add ranking score if available
                rankgpt_col = f'rankGPT_{os.getenv("RANKGPT_VARIANT")}'
                if rankgpt_col in paper:
                    paper_compact["ranking_score"] = paper[rankgpt_col]
                
                compact_output["papers"].append(paper_compact)
        
        # Ensure the base directory exists before writing result.json
        os.makedirs(base_path, exist_ok=True)
        
        with open(result_path, "w") as f:
            json.dump(compact_output, f, indent=2)

        os.makedirs(f"{base_path}/idea-novelty-checker", exist_ok=True)

        for file in [
            "input_most_relevant_papers",
            "most_relevant_papers",
            "embedding_ranked",
            "snippet_papers",
            "keyword_papers",
        ]:
            file_save = f"{base_path}/idea-novelty-checker/{file}.csv"
            data = ideanc_output["trace"].get(file)
            if isinstance(data, dict):
                pd.DataFrame(data.values()).to_csv(file_save, index=False)
            elif isinstance(data, pd.DataFrame):
                data.to_csv(file_save, index=False)

        metadata = {
            "input": ideanc_output["input"],
            "output": {
                file: ideanc_output["trace"][file]
                for file in ["idea_keywords", "title_keywords", "idea_priority_facets"]
            },
        }
        with open(ideanoveltychecker_path, "w") as f:
            json.dump(metadata, f)
    else:
        output["output"]["idea-novelty-checker"] = load_json(ideanoveltychecker_path)

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Run Idea Novelty Checker and/or detailed result saving with AI Scientist & Scideator."
    )
    parser.add_argument(
        "--idea",
        type=str,
        required=True,
        help="The research idea (as a string) to be processed.",
    )
    parser.add_argument(
        "--papers",
        type=str,
        default=None,
        help="A list of input paper IDs (comma separated).",
    )
    parser.add_argument(
        "--use_retrieval",
        default=True,
        help="Use the retrieve-then-rerank step. Accepts True/False (string) or boolean.",
    )
    parser.add_argument(
        "--ablation",
        default=False,
        help="Run in ablation mode to test different novelty checker components. Accepts True/False (string) or boolean.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="test_idea",
        help="Replace with your idea file name",
    )

    args = parser.parse_args()

    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v is None:
            return False
        s = str(v).strip().lower()
        if s in ("true", "t", "yes", "y", "1"):
            return True
        if s in ("false", "f", "no", "n", "0"):
            return False
        # Fallback: raise an error for unexpected values
        raise ValueError(f"Invalid boolean value: {v}")

    # Normalize boolean-like args to proper booleans (handles strings like "False")
    try:
        args.use_retrieval = str2bool(args.use_retrieval)
    except ValueError:
        args.use_retrieval = True
    try:
        args.ablation = str2bool(args.ablation)
    except ValueError:
        args.ablation = False

    input_papers = []
    if args.papers is not None:
        input_papers = [i.strip() for i in args.papers.split(",")]
    results = asyncio.run(
        get_result(
            args.idea, args.papers, args.use_retrieval, args.ablation, args.save_path
        )
    )


if __name__ == "__main__":
    load_env()  # load your .env/config.yaml variables into os.environ
    main()
