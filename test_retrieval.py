import asyncio
import os
from noveltychecker.retrieval.query_based_retrieval import get_query_based_papers_helper

async def test_retrieval():
    idea = "Using reinforcement learning for optimizing neural network architectures."
    
    print("Testing query_based_retrieval...")
    try:
        result = await get_query_based_papers_helper(idea)
        print("Success:", result)
    except Exception as e:
        print("Error:", str(e))
        # To debug further, add prints in query_based_retrieval.py
        # E.g., in fetch_papers_for_query, print(type(output), output) before line 55

asyncio.run(test_retrieval())