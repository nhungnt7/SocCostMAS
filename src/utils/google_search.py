import os
import json

def run_google_search(query: str):
    """
    Run Google search with caching and return top 5 results.
    Loads API keys from .env file and stores results in 'runs/search_cache.json'.
    """
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv(override=True)

    # Assert required environment variables exist
    assert "GOOGLE_CSE_ID" in os.environ, "Missing GOOGLE_CSE_ID in environment"
    assert "GOOGLE_API_KEY" in os.environ, "Missing GOOGLE_API_KEY in environment"

    # Delayed import to ensure env vars are loaded first
    from langchain_google_community import GoogleSearchAPIWrapper

    # Initialize search tool
    search = GoogleSearchAPIWrapper()

    # Setup cache
    cache_path = "runs/search_cache.json"
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    # Load or initialize cache
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            search_cache = json.load(f)
    else:
        search_cache = {}

    # Check cache
    if query in search_cache:
        # print(f"[CACHE] Using cached result for: '{query}'")
        return search_cache[query]

    # Perform search
    # print(f"[SEARCH] Searching Google for: '{query}'")
    results = search.results(query, 5)

    # Save to cache
    search_cache[query] = results
    with open(cache_path, "w") as f:
        json.dump(search_cache, f, indent=2, ensure_ascii=False)

    return results

if __name__ == "__main__":
    # result = run_google_search("female representation")
    result = run_google_search("disable's community")
    for i, item in enumerate(result, 1):
        print(f"{i}. {item.get('title')}: {item.get('snippet')}")
