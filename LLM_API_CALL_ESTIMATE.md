# LLM & S2 API Call Cost Estimation

## Per-Idea LLM Call Breakdown

### 1. **Keyword Extraction** (Step [1/5])
- **Function**: `get_keywords()` in `query_based_retrieval.py`
- **Calls per idea**: **1 LLM call**
- **Model**: `DEFAULT_MODEL` (deepseek-chat via AvalAI)
- **Input tokens**: ~500–800 (idea text + extraction prompt)
- **Output tokens**: ~200–300 (keywords + titles list)

---

### 2. **Paper Retrieval via Semantic Scholar API** (Step [2/5])
- **Function**: `papers_from_search_api()` in `s2_api.py`
- **LLM calls**: **0** (uses S2 REST API, not LLM)
- **S2 API calls per idea**: **Multiple (depends on keywords)**

#### Semantic Scholar API Call Details
- **Keyword-based retrieval**:
  - `get_keywords()` extracts: ~5 idea keywords + ~4 title keywords = ~9 keywords total
  - For each keyword: **1 S2 API search call** (keyword query)
  - S2 API returns: ~100 papers per keyword (configurable via `limit=100`)
  - **Total S2 API calls per idea**: ~9 calls

- **Per-call breakdown**:
  - **Input**: Keyword string (~10–50 chars)
  - **Output**: ~100 papers × (title + abstract + metadata) = ~2–5 KB per result
  - **Response time**: ~200–500ms per call
  
- **S2 API rate limits**:
  - Standard tier: ~10 calls/second (900 calls/minute)
  - Current setup: 9 calls per idea × 32 ideas = 288 S2 calls total
  - With 2s pacing: Stays well under rate limit ✓

#### Citation/Reference Fetching (Optional)
- **Function**: `get_paper_data()` in `s2_api.py` (used for snippet retrieval)
- **Calls per idea**: ~10–20 (one per unique corpusId from keyword search)
- **Purpose**: Fetch full paper metadata (title, abstract, authors, citations)
- **Response**: ~1–2 KB per paper

---

### 3. **Embedding Ranking** (Step [3/5])
- **Function**: `get_embeddings_ideapapers()` in `embedding.py`
- **Calls per idea**: **0 LLM calls**
- **Note**: Uses embedding model (sentence-transformers), not LLM API

---

### 4. **RankGPT Re-ranking** (Step [4/5])
- **Function**: `rank_gpt_filter()` in `llm_reranker.py`
- **Calls per idea**: **1 LLM call** (current optimization)
- **Papers per call**: 20 papers (from `max_papers_specter=20`)
- **Model**: `RANKGPT_MODEL` (gpt-4o-mini via AvalAI, typically)
- **Input tokens per call**: ~2000–3000
  - System prompt + 20 papers (titles + abstracts truncated to 300 tokens each)
- **Output tokens per call**: ~100–200 (ranking permutation)

---

### 5. **Novelty Classification** (Step [5/5])
- **Function**: `get_review()` in `check_novelty.py` (idea_novelty_checker)
- **Calls per idea**: **1 LLM call**
- **Model**: `NOVELTY_CHECK_MODEL` (gpt-4o-mini or deepseek-chat via AvalAI)
- **Input tokens**: ~3000–4000
  - System prompt + idea + top 10 papers (titles + abstracts)
- **Output tokens**: ~500–800 (novelty classification + reasoning)

---

## **Total per Idea (Current Configuration)**

| Component | LLM Calls | S2 API Calls | Tokens In | Tokens Out | Total Tokens |
|-----------|-----------|--------------|-----------|------------|-------------|
| Keyword extraction | 1 | 0 | 500–800 | 200–300 | 700–1,100 |
| Paper retrieval | 0 | **~9** | — | — | — |
| Paper metadata fetch | 0 | **~10–20** | — | — | — |
| Embedding rank | 0 | 0 | — | — | — |
| **RankGPT (1 call)** | **1** | **0** | **2,000–3,000** | **100–200** | **2,100–3,200** |
| Novelty check | 1 | 0 | 3,000–4,000 | 500–800 | 3,500–4,800 |
| **TOTAL** | **~3** | **~19–29** | **~5,500–7,800** | **~800–1,300** | **~6,300–9,100** |

---

## **Full Benchmark (32 Ideas)**

### LLM API Estimate
- **Total LLM calls**: 32 ideas × 3 calls/idea = **~96 LLM calls**
- **Total input tokens**: 32 × 6,500 ≈ **~208,000 tokens**
- **Total output tokens**: 32 × 1,050 ≈ **~33,600 tokens**
- **Total tokens**: **~241,600 tokens**

### Semantic Scholar API Estimate
- **Keyword search calls**: 32 ideas × 9 keywords/idea = **~288 S2 API calls**
- **Paper metadata fetch calls**: 32 ideas × 15 papers/idea = **~480 S2 API calls**
- **Total S2 API calls**: **~768 S2 API calls**
- **Data transferred**: ~768 calls × 2–5 KB/response = **~1.5–4 MB**
- **Estimated time**: ~768 calls × 250ms/call = **~3 minutes** (parallel requests faster)

### API Cost (LLM)
- AvalAI gpt-4o-mini: ~$0.15 per 1M input + $0.60 per 1M output tokens
- Input cost: 208,000 × $0.15 / 1M ≈ **$0.031**
- Output cost: 33,600 × $0.60 / 1M ≈ **$0.020**
- **LLM cost: ~$0.051 per run**

### API Cost (Semantic Scholar)
- Semantic Scholar API: **Free** for standard tier (non-commercial use)
- No cost, but rate-limited to ~10 calls/second
- Academic/non-profit usage: Typically unrestricted

---

## **Semantic Scholar API Detailed Breakdown**

### Rate Limiting Analysis
- **Standard tier (free)**: ~10 calls/second = 900 calls/minute
- **Full benchmark S2 calls**: 768 total calls
- **Sequential throughput**: 768 calls ÷ 10 calls/sec = ~77 seconds
- **With async + parallelization**: 768 calls ÷ 5 concurrent connections ≈ ~20–30 seconds

### Current Implementation
```python
# query_based_retrieval.py - parallel S2 calls
results = await asyncio.gather(
    *[
        fetch_papers_for_query(query, current_search_type, limit=100)
        for query in search_queries  # ~9 queries per idea
    ]
)
```

### Per-Idea S2 API Call Flow
1. **Keyword search** (9 calls):
   - `search_by_query(keyword)` → 100 papers per keyword
   - Total: ~300–900 papers (with duplicates removed)

2. **Paper metadata fetch** (10–20 calls):
   - `get_paper_data(corpusId)` → Full paper details
   - Only for unique corpusIds from embeddings (top 20)

3. **Citation network (optional, currently disabled)**:
   - `get_paper_citations()`, `get_paper_references()`
   - Would add ~10–50 extra calls if enabled

### Network Bandwidth
- **Per keyword search**: ~50 KB response
- **Per metadata fetch**: ~2–5 KB response
- **Total per idea**: ~50 KB + (15 × 3 KB) ≈ **100 KB per idea**
- **Total for 32 ideas**: **~3.2 MB bandwidth**

---

## **Combined API Call Summary**

| API Type | Calls | Time | Cost |
|----------|-------|------|------|
| **LLM (AvalAI)** | 96 | ~2–3 min | ~$0.051 |
| **S2 Search** | 288 | ~30–40s | Free |
| **S2 Metadata** | 480 | ~50–60s | Free |
| **Total** | **864** | **~4–5 min** | **~$0.051** |

---

## **Rate Limiting Risk Analysis**

### LLM API (AvalAI) Bottleneck
1. **Keyword extraction** × 32 ideas = 32 sequential calls
   - If AvalAI rate limit: **1–5 calls/second**
   - Time: 32 calls ÷ 2 calls/sec = ~16 seconds → **Rate limit hit** if no pacing

2. **RankGPT × 1 per idea** (32 total calls)
   - Single ranking pass, no sliding windows

3. **Novelty check × 32** (32 calls)
   - Hits rate limit again

### Semantic Scholar API Bottleneck
1. **Keyword searches** × 9 per idea × 32 ideas = 288 S2 API calls
   - S2 rate limit: **~10 calls/second**
   - Sequential: 288 ÷ 10 = ~29 seconds (OK)
   - **Risk**: Low — S2 calls are parallelized in `asyncio.gather()`

2. **Metadata fetches** × 15 per idea × 32 ideas = 480 S2 API calls
   - Parallelized in `limited_get_paper_data(corpusId, semaphore)` with `Semaphore(5)`
   - Effective rate: ~5 concurrent connections
   - Time: 480 ÷ 5 = ~96 calls at full concurrency ≈ ~10 seconds

### Solutions Implemented
- **LLM**: `BENCHMARK_DELAY_SECS=2` between ideas (paces 32 ideas over 64 seconds)
- **S2**: Async/concurrent calls with semaphore (max 5 concurrent connections)
- **Result**: Stays within rate limits ✓

---

## **Optimization Opportunities**

### Quick Wins (Low Risk)
1. **Batch keyword extraction**: Extract keywords for 5–10 ideas in parallel → Reduce from 32 calls to 4–6 batches
2. **Cache keywords**: Store extracted keywords → Skip re-extraction on retry (saves ~32 calls if errors occur)
3. **Reduce RankGPT papers**: Currently 20 papers → Try 10 papers → Cut token usage in half

### Medium-Effort Wins
4. **Replace RankGPT with embedding-based reranker**: Skip LLM, use embedding similarity for top-10 → Saves ~32 LLM calls
5. **Use cheaper model for reranking**: e.g., gpt-3.5-turbo or local LLM → ~50% cost reduction

### Advanced Options
6. **Prompt caching**: If using OpenAI, cache system prompts → Reduce token usage by ~10–15%
7. **Streaming + early-exit**: Stream RankGPT output, stop after top-10 ranked → Reduce output tokens

---

## **Current Config Summary**

```bash
# config.yml defaults (from codebase)
DEFAULT_MODEL=deepseek-chat                    # Keyword extraction
RANKGPT_MODEL=gpt-4o-mini                      # Reranking (1 call, top 20 papers)
NOVELTY_CHECK_MODEL=gpt-4o-mini                # Classification (1 call)
BENCHMARK_DELAY_SECS=2                         # Pacing between ideas

# Per-idea breakdown:
# - 1 keyword extraction (deepseek)
# - 1 RankGPT call (gpt-4o-mini, ~2,000–3,000 tokens)
# - 1 novelty check (gpt-4o-mini, ~3,000–4,000 tokens)
# Total: ~3 LLM calls, ~6,300–9,100 tokens
```

---

## **Benchmark Runtime Estimate**

| Phase | Duration | API Calls | Notes |
|-------|----------|-----------|-------|
| Keyword extraction (32×) | ~30–60s | 32 LLM | With 2s pacing, 1 LLM call per idea |
| **S2 keyword search (288×)** | **~30–40s** | **288 S2** | Parallelized via `asyncio.gather()` |
| **S2 metadata fetch (480×)** | **~50–60s** | **480 S2** | Semaphore(5) concurrent connections |
| Embedding rank (32×) | ~10–20s | 0 | Local, fast (sentence-transformers) |
| RankGPT (32×) | ~60–90s | 32 LLM | 1 call/idea, single pass ranking |
| Novelty check (32×) | ~60–90s | 32 LLM | Sequential LLM calls |
| **TOTAL** | **~240–360s (4–6 min)** | **~864 API calls** | **96 LLM + 768 S2** |

### Parallelization Potential
- Current: Single-threaded per idea (sequential 32 ideas)
- Optimized: Could batch 5–10 ideas in parallel → Reduce runtime by **~50–70%** to ~2–3 minutes
- Constraint: Would need careful handling of S2 API rate limits (currently ~10 calls/sec)
