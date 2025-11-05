#!/usr/bin/env python3
"""
Test script to debug the Semantic Scholar snippet API response (WITHOUT API KEY)
"""

import asyncio
import sys
import json
import os
import aiohttp

# Add the project to path
sys.path.insert(0, '/Users/arengolazizian/Desktop/AI-Scientist/reference_repos/idea_novelty_checker')

from noveltychecker.utils.load_env import load_env

# Load environment
load_env()

async def test_snippet_api():
    """Test the snippet search API directly"""
    
    idea = "reinforcement learning neural architecture"
    
    print("=" * 80)
    print("SEMANTIC SCHOLAR SNIPPET API TEST (NO API KEY)")
    print("=" * 80)
    print(f"\nIdea: {idea}\n")
    
    # Check API key
    api_key = os.getenv("S2_API_KEY")
    print(f"S2_API_KEY configured: {'Yes' if api_key else 'No (using free tier rate limit)'}")
    
    # Call snippet API directly
    snippet_url = "https://api.semanticscholar.org/graph/v1/snippet/search/"
    params = {
        "query": idea,
        "fields": "corpusId,paperId,url,title,year,abstract,authors.name,openAccessPdf,fieldsOfStudy,citationCount,venue",
        "limit": 10
    }
    
    print(f"URL: {snippet_url}")
    print(f"Query: {idea}\n")
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(snippet_url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as response:
                print(f"Status Code: {response.status}")
                print(f"Response Headers: {dict(response.headers)[:500]}\n")
                
                data = await response.json()
                
                print(f"Response type: {type(data)}")
                print(f"Response content:\n{json.dumps(data, indent=2)}\n")
                
                if isinstance(data, dict):
                    print(f"Dict keys: {data.keys()}")
                    if "data" in data:
                        print(f"✓ Number of results: {len(data['data'])}")
                        if data['data']:
                            print(f"\nFirst result structure:")
                            first = data['data'][0]
                            print(f"  Keys: {list(first.keys())}")
                            print(f"  Full first result:\n{json.dumps(first, indent=4)}")
                    else:
                        print("⚠️  No 'data' key in response")
                elif isinstance(data, list):
                    print(f"✓ List with {len(data)} items")
                    if data:
                        print(f"\nFirst result structure:")
                        first = data[0]
                        print(f"  Keys: {list(first.keys())}")
                        print(f"  Full first result:\n{json.dumps(first, indent=4)}")
                else:
                    print(f"⚠️  Unexpected response type: {type(data)}")
                    
        except Exception as e:
            print(f"✗ Error: {type(e).__name__}: {e}")

if __name__ == "__main__":
    asyncio.run(test_snippet_api())

if __name__ == "__main__":
    asyncio.run(test_snippet_api())
