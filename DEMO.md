Awesome—let’s ship a crisp demo your interviewer can use in 2 modes:
	•	Playback: pick any of the 100 evaluation queries and show your precomputed results (no API key needed).
	•	Live search: type a new Portuguese query; BM25 works offline, Dense/Hybrid/Rerank work if an OpenAI key is set.

Below is a lightweight Streamlit app you can run locally or deploy on Streamlit Cloud / Hugging Face Spaces.

⸻

1) Files to add

requirements.txt

streamlit
pandas
numpy
pyarrow
rank_bm25
openai

streamlit_app.py

# -*- coding: utf-8 -*-
import os, math, json, unicodedata, re, time
import numpy as np
import pandas as pd
import streamlit as st
from rank_bm25 import BM25Okapi

# -----------------------------
# Paths (adjust if needed)
# -----------------------------
ITEMS_PARQUET   = "output/items_step4.parquet"             # Step 4
QUERIES_PARQUET = "output/queries_norm.parquet"            # Step 3
BM25_CANDS      = "output/bm25_candidates_top200.parquet"  # Step 5 (optional for playback)
DENSE_CANDS     = "output/dense_candidates_top200.parquet" # Step 6 (optional)
HYBRID_TOP20    = "output/results_top20.parquet"           # Step 7 (optional)
RERANK_TOP20    = "output/results_top20_reranked.parquet"  # Step 8 (optional)
ITEM_EMB        = "output/item_embeddings.parquet"         # Step 6 cache (optional for live dense)
QUERY_EMB       = "output/query_embeddings.parquet"        # not required for live
IMG_PREFIX = "https://static.ifood-static.com.br/image/upload/t_low/pratos/"

# -----------------------------
# Small text utils (PT folding)
# -----------------------------
_WS = re.compile(r"\s+")
_CLEAN = re.compile(r"[^\w\s]")

def strip_accents(s: str) -> str:
    if not isinstance(s, str): return ""
    nfkd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))

def fold_text(s: str) -> str:
    if not isinstance(s, str): return ""
    s = strip_accents(s.lower())
    s = s.replace("-", " ").replace("/", " ")
    s = _CLEAN.sub(" ", s)
    return _WS.sub(" ", s).strip()

def tokenize_folded(text: str):
    return text.split()

def first_n(s: str, n: int = 300) -> str:
    s = str(s or "")
    return s if len(s) <= n else s[:n] + "…"

def first_image_url(images_val):
    try:
        if isinstance(images_val, list) and images_val:
            v0 = images_val[0]
            if isinstance(v0, dict):
                cand = v0.get("image_str") or v0.get("url") or ""
            else:
                cand = str(v0)
        elif isinstance(images_val, dict):
            cand = images_val.get("image_str") or images_val.get("url") or ""
        else:
            cand = str(images_val or "")
        if cand.startswith("http"): return cand
        return IMG_PREFIX + cand if cand else ""
    except Exception:
        return ""

# -----------------------------
# Load artifacts (cached)
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_core():
    items = pd.read_parquet(ITEMS_PARQUET)
    # Build BM25 corpus on folded weighted text
    if "canonical_weighted_folded" in items.columns:
        text_col = "canonical_weighted_folded"
    else:
        text_col = "canonical_sparse_folded"
    corpus = items[text_col].fillna("").astype(str).tolist()
    tokens = [tokenize_folded(c) for c in corpus]
    bm25 = BM25Okapi(tokens, k1=1.5, b=0.75)

    # Optional: item embeddings for live dense/hybrid
    item_emb = None
    if os.path.exists(ITEM_EMB):
        item_emb = pd.read_parquet(ITEM_EMB)
    return items, bm25, tokens, text_col, item_emb

@st.cache_resource(show_spinner=False)
def load_playback():
    qs = pd.read_parquet(QUERIES_PARQUET) if os.path.exists(QUERIES_PARQUET) else None
    bm25_df = pd.read_parquet(BM25_CANDS) if os.path.exists(BM25_CANDS) else None
    dense_df = pd.read_parquet(DENSE_CANDS) if os.path.exists(DENSE_CANDS) else None
    hybrid_df = pd.read_parquet(HYBRID_TOP20) if os.path.exists(HYBRID_TOP20) else None
    rerank_df = pd.read_parquet(RERANK_TOP20) if os.path.exists(RERANK_TOP20) else None
    return qs, bm25_df, dense_df, hybrid_df, rerank_df

# -----------------------------
# Dense embeddings (OpenAI)
# -----------------------------
def get_openai_embed_fn():
    try:
        from openai import OpenAI
        client = OpenAI()
        def _emb(model, inputs):
            r = client.embeddings.create(model=model, input=inputs)
            return [d.embedding for d in r.data]
        return _emb
    except Exception:
        import openai as _openai
        def _emb(model, inputs):
            r = _openai.Embedding.create(model=model, input=inputs)
            data = sorted(r["data"], key=lambda x: x["index"])
            return [d["embedding"] for d in data]
        return _emb

def l2(a):
    a = a.astype(np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, 1e-12)

def cosine_topk_single(qv, item_mat, k=200):
    sims = item_mat @ qv  # (n_items,)
    if k >= len(sims):
        idx = np.argsort(-sims)
    else:
        idx = np.argpartition(-sims, k)[:k]
        idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]

# -----------------------------
# Hybrid (single-query)
# -----------------------------
def rrf(rank, k=60.0):
    return 0.0 if rank is None else 1.0 / (k + rank)

def hybrid_fuse_single(q_text, items, bm25, tokens, dense_hits=None, bm25_hits=None, top_k=20,
                       rrf_k=60.0, w_dense=0.6, w_bm25=0.3, w_bonus=0.1):
    # BM25 scores
    q_folded = fold_text(q_text)
    q_toks = tokenize_folded(q_folded)
    bm25_scores = np.array(bm25.get_scores(q_toks))
    bm25_top = np.argsort(-bm25_scores)[:200]
    if bm25_hits is None:
        bm25_hits = {int(i): (r+1, float(bm25_scores[i])) for r, i in enumerate(bm25_top)}

    # Dense provided
    if dense_hits is None:
        dense_hits = {}  # idx -> (rank, score)

    # Union
    all_idx = sorted(set(bm25_hits.keys()) | set(dense_hits.keys()))
    rows = []
    for doc_idx in all_idx:
        b = bm25_hits.get(doc_idx, (None, None))
        d = dense_hits.get(doc_idx, (None, None))
        rrf_score = rrf(b[0], rrf_k) + rrf(d[0], rrf_k)

        # per-query minmax later; here keep raw
        rows.append({
            "item_row": doc_idx,
            "bm25_rank": b[0],
            "bm25_score": b[1],
            "dense_rank": d[0],
            "dense_score": d[1],
            "rrf": rrf_score,
        })
    df = pd.DataFrame(rows)

    # Normalize per column
    def minmax(s):
        x = s.astype(float).to_numpy()
        if len(x)==0 or not np.isfinite(x).any(): return pd.Series(np.zeros_like(x), index=s.index)
        lo, hi = np.nanmin(x), np.nanmax(x)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi-lo<=1e-12:
            return pd.Series(np.zeros_like(x), index=s.index)
        return (s - lo) / (hi - lo + 1e-12)

    df["dense_norm"] = minmax(df["dense_score"].fillna(0.0))
    df["bm25_norm"]  = minmax(df["bm25_score"].fillna(0.0))
    df["rrf_norm"]   = minmax(df["rrf"].fillna(0.0))

    # Simple taxonomy/diet soft bonus (use taxonomy_path & booleans)
    def taxo_bonus(row):
        item = items.iloc[row["item_row"]]
        taxo = fold_text(str(item.get("taxonomy_path","")))
        qf = fold_text(q_text)
        bonus = 0.0
        for kw in ["pizza","sanduiche","hamburguer","acai","sushi","salada","massa","macarrao","batata"]:
            if kw in qf and kw in taxo:
                bonus = 0.10; break
        # diet boosts
        if ("vegano" in qf or "vegan" in qf) and bool(item.get("vegan")): bonus += 0.10
        if ("sem lactose" in qf or "lactose free" in qf) and bool(item.get("lacFree")): bonus += 0.10
        return min(bonus, 0.3)
    df["taxo_bonus"] = df.apply(taxo_bonus, axis=1)

    df["blend"] = w_dense*df["dense_norm"] + w_bm25*df["bm25_norm"] + w_bonus*df["taxo_bonus"]
    df["final_score"] = 0.5*df["rrf_norm"] + 0.5*df["blend"]

    df = df.sort_values("final_score", ascending=False).head(top_k).copy()
    # attach item fields
    take = items.iloc[df["item_row"].tolist()].copy()
    df["itemId"] = take["itemId"].values
    df["name"] = take["name"].values
    df["category_name"] = take["category_name"].values
    df["taxonomy_path"] = take["taxonomy_path"].values
    df["images"] = take["images"].values if "images" in take.columns else ""
    return df

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="SemSearch Demo (PT Food)", layout="wide")
st.title("🍕 Semantic Search Demo (Português)")

items, bm25, tokens, item_text_col, item_emb_df = load_core()
qs, bm25_df_pb, dense_df_pb, hybrid_df_pb, rerank_df_pb = load_playback()

colL, colR = st.columns([2,1])
with colL:
    mode = st.radio("Modo", ["Playback (100 queries)", "Live"], horizontal=True)
with colR:
    method = st.radio("Método", ["BM25", "Dense", "Hybrid", "Hybrid+Rerank (precomp)"], horizontal=False)

st.markdown("---")

# -----------------------------
# Playback mode
# -----------------------------
if mode == "Playback (100 queries)":
    if qs is None or hybrid_df_pb is None:
        st.warning("Arquivos de playback não encontrados. Use modo Live ou gere Steps 5–8.")
    else:
        # Build a query picker
        qs_view = qs.copy()
        if "q_idx" not in qs_view.columns:
            qs_view = qs_view.reset_index(drop=True)
            qs_view["q_idx"] = np.arange(len(qs_view))
        qs_view["label"] = qs_view["q_idx"].astype(str) + " — " + qs_view["search_term_pt"].astype(str)
        choice = st.selectbox("Escolha uma consulta", qs_view["label"].tolist(), index=0)
        q_idx = int(choice.split(" — ")[0])
        q_text = qs_view.loc[qs_view["q_idx"]==q_idx, "search_term_pt"].values[0]

        # Slice the right dataframe
        if method == "BM25" and bm25_df_pb is not None:
            block = bm25_df_pb[bm25_df_pb.q_idx==q_idx].sort_values("rank").head(20).copy()
            block["final_score_display"] = block["bm25_score"]
        elif method == "Dense" and dense_df_pb is not None:
            block = dense_df_pb[dense_df_pb.q_idx==q_idx].sort_values("dense_rank").head(20).copy()
            block["final_score_display"] = block["dense_score"]
        elif method == "Hybrid+Rerank (precomp)" and rerank_df_pb is not None:
            block = rerank_df_pb[rerank_df_pb.q_idx==q_idx].sort_values("rank").head(20).copy()
            block["final_score_display"] = block.get("final_score_reranked", block.get("final_score", 0.0))
        else:
            block = hybrid_df_pb[hybrid_df_pb.q_idx==q_idx].sort_values("rank").head(20).copy()
            block["final_score_display"] = block.get("final_score", 0.0)

        st.subheader(f"Consulta: {q_text}")
        # Render top 5 cards
        show_df = []
        for _, r in block.head(5).iterrows():
            img = first_image_url(items.loc[items["itemId"]==r["itemId"], "images"].iloc[0]) if "images" in items.columns else ""
            with st.container(border=True):
                st.markdown(f"**{r.get('name','')}**")
                st.caption(f"{r.get('category_name','')} • {r.get('taxonomy_path','')}")
                if img:
                    st.image(img, width=180)
                st.write(f"Score: {r.get('final_score_display'):.3f}")
                why = r.get("llm_why","")
                if why:
                    st.caption(f"📝 {why}")
        with st.expander("Ver Top-20 detalhado"):
            st.dataframe(block)

# -----------------------------
# Live mode
# -----------------------------
else:
    q_live = st.text_input("Digite uma consulta em português", value="Pizza de massa fina assada em forno a lenha")
    topk = st.slider("Top-K para exibir", 5, 50, 20, 5)
    use_llm = st.checkbox("Reclassificar (LLM) — gpt-4.1-mini", value=False, help="Requer OPENAI_API_KEY")

    # Dense prep
    item_mat = None
    emb_fn = None
    model_name = st.selectbox("Modelo de embedding", ["text-embedding-3-large", "text-embedding-3-small"], index=0)
    if method in ("Dense", "Hybrid") and item_emb_df is None:
        st.warning("`output/item_embeddings.parquet` não encontrado. Gere Step 6 ou use BM25/Hybrid+Rerank (precomp).")
    if item_emb_df is not None:
        item_mat = l2(np.vstack(item_emb_df["embedding"].apply(lambda v: np.array(v, dtype=np.float32)).tolist()))
        # query emb function
        if method in ("Dense", "Hybrid") or use_llm:
            try:
                emb_fn = get_openai_embed_fn()
            except Exception:
                emb_fn = None

    if st.button("🔎 Buscar"):
        if not q_live.strip():
            st.stop()

        # BM25 candidates for live
        q_folded = fold_text(q_live)
        bm25_scores = np.array(bm25.get_scores(tokenize_folded(q_folded)))
        bm25_top_idx = np.argsort(-bm25_scores)[:200]
        bm25_hits = {int(i): (r+1, float(bm25_scores[i])) for r, i in enumerate(bm25_top_idx)}

        dense_hits = None
        if method in ("Dense", "Hybrid"):
            if emb_fn is None or item_mat is None:
                st.error("Embeddings indisponíveis. Configure OPENAI_API_KEY e gere item_embeddings.parquet.")
                st.stop()
            # embed query
            try:
                qv = np.array(emb_fn(model_name, [q_live])[0], dtype=np.float32)
                qv = qv / max(np.linalg.norm(qv), 1e-12)
                idx, sims = cosine_topk_single(qv, item_mat, k=200)
                dense_hits = {int(i): (r+1, float(sims[r])) for r, i in enumerate(idx)}
            except Exception as e:
                st.error(f"Falha ao criar embedding de consulta: {e}")
                st.stop()

        if method == "BM25":
            res = hybrid_fuse_single(q_live, items, bm25, tokens, dense_hits={}, bm25_hits=bm25_hits, top_k=topk)
        elif method == "Dense":
            res = hybrid_fuse_single(q_live, items, bm25, tokens, dense_hits=dense_hits, bm25_hits={}, top_k=topk)
        elif method == "Hybrid":
            res = hybrid_fuse_single(q_live, items, bm25, tokens, dense_hits=dense_hits, bm25_hits=bm25_hits, top_k=topk)
        else:
            st.info("Rerank precomp só no modo Playback. Use Hybrid aqui.")
            res = hybrid_fuse_single(q_live, items, bm25, tokens, dense_hits=dense_hits or {}, bm25_hits=bm25_hits, top_k=topk)

        st.subheader(f"Resultados para: {q_live}")
        for _, r in res.head(5).iterrows():
            img = first_image_url(r.get("images"))
            with st.container(border=True):
                st.markdown(f"**{r.get('name','')}**")
                st.caption(f"{r.get('category_name','')} • {r.get('taxonomy_path','')}")
                if img:
                    st.image(img, width=180)
                st.write(f"Score: {r.get('final_score'):.3f}")

        with st.expander("Top-20 (detalhes)"):
            st.dataframe(res)

        # Optional: quick LLM rerank live (single call; short JSON)
        if use_llm:
            try:
                from openai import OpenAI
                client = OpenAI()
                items_block = []
                for _, rr in res.head(20).iterrows():
                    items_block.append({
                        "itemId": str(rr["itemId"]),
                        "nome": str(rr.get("name","")),
                        "categoria": str(rr.get("category_name","")),
                        "taxonomia": str(rr.get("taxonomy_path","")),
                        "descricao": first_n(items.loc[items["itemId"]==rr["itemId"], "description"].iloc[0] if "description" in items.columns else "", 300),
                        "tags": " ".join([
                            str(items.loc[items["itemId"]==rr["itemId"], "tags_pt_controlled"].iloc[0]) if "tags_pt_controlled" in items.columns else "",
                            str(items.loc[items["itemId"]==rr["itemId"], "bool_pt_text"].iloc[0]) if "bool_pt_text" in items.columns else "",
                            str(items.loc[items["itemId"]==rr["itemId"], "tags_raw_tokens"].iloc[0]) if "tags_raw_tokens" in items.columns else "",
                        ]).strip()
                    })
                system = ("Você é um reclassificador de busca gastronômica. Avalie relevância (0–5). "
                          "Recompense 'forno a lenha', 'massa fina', 'carregado' e restrições ('vegano', 'sem lactose'). "
                          "Responda SOMENTE em JSON (array de objetos).")
                user = json.dumps({"consulta": q_live, "itens": items_block,
                                   "instrucao_saida": "Cada item: {'itemId','score','why'}"}, ensure_ascii=False)
                out = client.chat.completions.create(
                    model="gpt-4.1-mini", temperature=0,
                    messages=[{"role":"system","content":system},{"role":"user","content":user}]
                )
                text = out.choices[0].message.content
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.DOTALL)
                arr = json.loads(text if text.strip().startswith("[") else re.search(r"\[.*\]", text, flags=re.DOTALL).group(0))
                score_map = {str(o["itemId"]): (float(o.get("score",0)), str(o.get("why",""))) for o in arr if "itemId" in o}
                res2 = res.head(20).copy()
                res2["llm_score"] = res2["itemId"].astype(str).map(lambda i: score_map.get(i,(0.0,""))[0])
                res2["llm_why"]   = res2["itemId"].astype(str).map(lambda i: score_map.get(i,(0.0,""))[1])
                res2["llm_norm"]  = (res2["llm_score"] / 5.0).clip(0,1)
                # mix with hybrid (normalize per query – already single query)
                # just a simple blend for display
                mmin, mmax = float(res["final_score"].min()), float(res["final_score"].max())
                hyb_norm = (res["final_score"] - mmin) / (mmax - mmin + 1e-12)
                res2["final_reranked"] = 0.8*res2["llm_norm"] + 0.2*hyb_norm.values
                res2 = res2.sort_values("final_reranked", ascending=False).reset_index(drop=True)

                st.subheader("Reclassificação (LLM) — Top 5")
                for _, r in res2.head(5).iterrows():
                    img = first_image_url(r.get("images"))
                    with st.container(border=True):
                        st.markdown(f"**{r.get('name','')}**")
                        st.caption(f"{r.get('category_name','')} • {r.get('taxonomy_path','')}")
                        if img: st.image(img, width=180)
                        st.write(f"Score (rerank): {r.get('final_reranked'):.3f}")
                        if r.get("llm_why",""): st.caption(f"📝 {r['llm_why']}")
            except Exception as e:
                st.error(f"Falha na reclassificação: {e}")


⸻

2) How to run locally

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...   # only needed for live Dense/Hybrid/LLM
streamlit run streamlit_app.py

	•	For Playback, you don’t need an API key (uses your precomputed parquet files).
	•	For Live, BM25 works without a key; Dense/Hybrid/LLM need OPENAI_API_KEY and output/item_embeddings.parquet.

⸻

3) How to deploy fast

Streamlit Community Cloud
	1.	Push repo to GitHub with streamlit_app.py, requirements.txt, and your /output artifacts (or a smaller subset).
	2.	On share.streamlit.io: “New app” → select repo/branch → streamlit_app.py.
	3.	Add OPENAI_API_KEY in Secrets if you’ll demo live Dense/LLM.

Hugging Face Spaces (Streamlit)
	1.	Create new Space → “Streamlit”.
	2.	Upload the same files.
	3.	Set Repository secrets with OPENAI_API_KEY for live mode.

⸻

4) Demo script (what to show)
	1.	Playback → Hybrid+Rerank
Pick: “Pizza de massa fina assada em forno a lenha” and “Batatas fritas de rua carregadas”.
Show Top-5 with images + “why”. Open the Top-20 expander to highlight thin-crust/wood-fired & “carregado”.
	2.	Switch to BM25 / Dense / Hybrid to show how rankings change (quick ablation feel).
	3.	Live: type a fresh query (e.g., “sanduíche vegano sem lactose”) and show:
	•	BM25 results instantly.
	•	Dense/Hybrid (with key) then optional LLM rerank.
	4.	Mention caching & rate limits (Step 11): embeddings cached; one LLM call per query.

That’s it — this delivers a smooth, visual demo with clear toggles to showcase your modeling choices and improvements.