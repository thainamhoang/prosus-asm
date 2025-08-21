# Semantic Search for Portuguese Food Menus

A compact, production-lean pipeline that matches natural-language queries in Portuguese to the most relevant menu items. It blends sparse (BM25), dense embeddings (OpenAI), hybrid fusion, and an LLM re-ranker to return strong Top-k results with transparent rationales.

⸻

## 1. What this project is
- Goal: Given a query like `Pizza de massa fina assada em forno a lenha`, return the most relevant items across ~5k curated menu items, all in PT-BR.
- Core idea: Use Portuguese-aware normalization, build canonical field-weighted text for each item, retrieve with BM25 and dense embeddings, fuse them with RRF + soft business priors, optionally re-rank with a short PT prompt, and finally format Top-5 with images and "why".

⸻

## 2. Data
- queries.csv — 100 Portuguese search strings.
- 5k_items_curated.csv — 5k items with:
  - `itemId`, `merchantId`
  - `itemMetadata` (expanded in preprocessing): name, category_name, description, images, price, taxonomy (l0/l1/l2), booleans (vegan, lacFree, organic), and tags ([{key, value: [..]}]).
  - `itemProfile`
  - Image URL rule: `https://static.ifood-static.com.br/image/upload/t_low/pratos/<image_str>`

⸻

## 3. Pipeline

### 3.1. Preprocessing (done)
- Expand nested fields (taxonomy &rarr; taxonomy_l0/l1/l2, images list &rarr; first URL, etc.).
- Remove duplicates on stable keys (`itemId`, `name` + `merchantId` heuristics).
- Sanity checks for missing critical text (`name`, `description`) &rarr; filled with "".

### 3.2. Portuguese-aware normalization + canonical item text
- Folding: lowercase, remove diacritics, light punctuation cleanup; keep original PT for display and folded for retrieval.
- Query synonyms (folded, tiny map): e.g., "cachorro-quente" &harr; "hot dog", "açaí" &rarr; "acai", "forno a lenha/forno de lenha", etc.
- Tags.
  - Explode tags into (key, value) pairs.
  - Create boolean indicators per pair (no guessing).
  - Build tags_raw_tokens for retrieval, excluding noisy values like NOT_APPLICABLE and very common pairs (df_ratio > 0.5).
- Trustworthy booleans &rarr; PT tokens: `vegan` &rarr; "vegano", `lacFree` &rarr; "sem lactose", `organic` &rarr; "orgânico".
- Optional controlled PT labels via a small CSV dictionary (humanized tags).
- Canonical strings:
  - Dense/embeddings text (clean, labeled): `canonical_dense_pt`
  - Sparse/BM25 text with field weights via repetition:
    - name $\times$ 4, (tags + taxonomy + booleans) $\times$ 2, description $\times$ 1–2, category $\times$ 1.
    - Stored in canonical_sparse_pt (and folded `canonical_sparse_folded`)
  - Also keep taxonomy_path = `l0` > `l1` > `l2`

### 3.3. Sparse retrieval (BM25)
- Tokenize folded text, light PT stopword removal.
- Index canonical_weighted_folded (or `canonical_sparse_folded`).
- For each folded query (with optional synonym expansion), return Top-200 BM25 candidates.

### 3.4. Dense retrieval (OpenAI embeddings)
- Model: `text-embedding-3-large`.
- Embed items once (`canonical_dense_pt`) and 100 queries (`query_pt`).
- L2-normalize vectors and compute cosine similarity.
- Return Top-200 dense candidates per query.
- Caching: vectors saved to Parquet so re-runs are cheap.

### 3.5. Hybrid retrieval & fusion
- Union the BM25 and dense candidate sets per query.
- RRF (Reciprocal Rank Fusion): $\sum 1/(k + rank_i)$  with $k \approx 60$.
- Blend normalized signals:
final = 0.6 $\times$ dense_norm + 0.3 $\times$ bm25_norm + 0.1 $\times$ taxo/diet_bonus
- Taxonomy/diet bonus (soft):
  - If query mentions dish families (pizza, sanduíche, açaí…), small bonus when taxonomy_path matches.
  - If query mentions vegano / sem lactose / sem glúten:
    - Hard filter (optional) or strong boost using booleans and tag indicators.

### 3.6. LLM re-ranking
- Model: `gpt-4.1`. One call per query over its Top-20.
- Prompt in PT (JSON-only): Provide name, category_name, taxonomy, a short description slice, and relevant tags.
Ask for {"score": 0..5, "why": "1 frase"} per item.
- Combine: 0.8 $\times$ llm_norm + 0.2 $\times$ hybrid_norm.
- Keep the "why" text for final output.

### 3.7. Result formatting
- For each query, produce Top-5 with:
  - query, rank, itemId, item_name, category_name, image_url, final_score, why
- Image URL: use full URL if present; otherwise prefix + image_str.

### 3.8. Evaluation & ablations (lite)
- Generate an ablation sheet (CSV) with Top-1/Top-3 previews across BM25 / Dense / Hybrid / Hybrid+Rerank for 10 queries so a reviewer can quickly mark Y/N.
⸻

## 4. Why this works
- Portuguese-aware normalization reduces noise without over-stemming food terms.
- Field-weighted text makes BM25 competitive on intent-critical phrases (e.g., "forno a lenha", "massa fina", "carregado").
- Dense retrieval captures semantics and synonymy.
- Hybrid fusion (RRF + blend) is robust when one signal fails.
- LLM re-ranker resolves fine-grained modifiers and dish-type mismatches, and explains the choice ("why").

## 5. How to run

Requires Python 3.10+

```bash
pip install -r requirements.txt
```

### 5.1. Set your OpenAI API key

Create a `.env` file in the root directory with your OpenAI API key:
```
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_BASE_URL=your_openai_base_url_here
```
### 5.2. Pipeline
- Run Preprocessing notebook to prepare the data.
- Run Pipeline notebook to execute the full pipeline.
- Fill Y/N by hand later. I did not include metrics/before-after in this submission.

⸻

## 6. Expected outputs
- output/results_top5.csv — the deliverable: Top-5 items per query with image URL and a short "why".
- output/results_top20.parquet — hybrid Top-20 before re-rank.
- output/results_top20_reranked.parquet — after LLM re-rank (if enabled).
- Embedding + BM25 candidate caches to avoid re-compute.

⸻

## 7. Assumptions & trade-offs
- Multilingual embedding quality (OpenAI) is strong in PT-BR; …-large improves recall but costs more (and takes more time to run).
- BM25 field weighting uses repetition to approximate fractional weights (e.g., description ~1.5× &rarr; duplicated).
- Taxonomy/diet boosts are soft by default (configurable hard filter).
- Reranker adds accuracy (esp. modifiers like massa fina, forno a lenha, carregado) at modest cost (≤100 calls).

⸻

## 8. Future improvements
- Lightweight spell/diacritic correction (e.g., "baurú"&rarr;"bauru").
- Diversity rule to limit near-duplicates from the same merchant.
- Popularity tie-breakers using total_orders / reorderRate as ε-priors.
- Image embeddings to catch visual cues (e.g., what "carregado" looks like).
- A small cross-encoder trained on a few hundred hand-labeled pairs.
