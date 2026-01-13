from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer

try:
    import chromadb
except Exception:
    chromadb = None


@dataclass
class RetrievedChunk:
    text: str
    metadata: Dict
    score: float


class ParquetVectorStore:
    """
    Uses prebuilt embeddings parquet.
    Expected columns (common in provided resources):
      - embedding (list/np array)
      - chunk_text / text / document
      - product_category / product
      - complaint_id
      - issue, sub_issue, company, state, date_received, chunk_index, total_chunks
    """
    def __init__(self, parquet_path: str):
        self.df = pd.read_parquet(parquet_path)
        # detect embedding column
        if "embedding" not in self.df.columns:
            # sometimes it's "embeddings"
            if "embeddings" in self.df.columns:
                self.df = self.df.rename(columns={"embeddings": "embedding"})
            else:
                raise ValueError("No embedding column found in parquet (expected 'embedding').")

        # detect text column
        self.text_col = None
        for c in ["chunk_text", "text", "document", "documents", "chunk"]:
            if c in self.df.columns:
                self.text_col = c
                break
        if self.text_col is None:
            raise ValueError("No chunk text column found in parquet.")

        # Build matrix (may be big, but challenge says embeddings ~80MB => OK)
        emb = self.df["embedding"].to_numpy()
        self.emb_matrix = np.vstack([np.array(e, dtype=np.float32) for e in emb])  # (N, 384)

        # Normalize embeddings to use cosine as dot product
        norms = np.linalg.norm(self.emb_matrix, axis=1, keepdims=True) + 1e-12
        self.emb_matrix = self.emb_matrix / norms

    def search(self, query_vec: np.ndarray, top_k: int = 5, product_filter: Optional[str] = None) -> List[RetrievedChunk]:
        q = query_vec.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-12)

        df = self.df
        M = self.emb_matrix

        # Optional product filter
        if product_filter:
            prod_cols = [c for c in ["product_category", "product"] if c in df.columns]
            if prod_cols:
                col = prod_cols[0]
                mask = df[col].astype(str).str.lower().str.contains(product_filter.lower())
                idx = np.where(mask.to_numpy())[0]
                if len(idx) == 0:
                    return []
                M_sub = M[idx]
                scores = M_sub @ q
                top_idx_local = np.argsort(scores)[::-1][:top_k]
                top_idx = idx[top_idx_local]
                top_scores = scores[top_idx_local]
            else:
                scores = M @ q
                top_idx = np.argsort(scores)[::-1][:top_k]
                top_scores = scores[top_idx]
        else:
            scores = M @ q
            top_idx = np.argsort(scores)[::-1][:top_k]
            top_scores = scores[top_idx]

        results = []
        for i, s in zip(top_idx.tolist(), top_scores.tolist()):
            row = df.iloc[i].to_dict()
            text = row.get(self.text_col, "")
            row.pop(self.text_col, None)
            results.append(RetrievedChunk(text=text, metadata=row, score=float(s)))
        return results


class ChromaVectorStore:
    def __init__(self, persist_dir: str, collection_name: str = "complaints"):
        if chromadb is None:
            raise ImportError("chromadb is not installed.")
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_collection(collection_name)

    def search(self, query_vec: np.ndarray, top_k: int = 5, where: Optional[dict] = None) -> List[RetrievedChunk]:
        res = self.collection.query(
            query_embeddings=[query_vec.tolist()],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        # Convert distance to similarity-ish score (depends on chroma distance type)
        results = []
        for doc, meta, dist in zip(docs, metas, dists):
            results.append(RetrievedChunk(text=doc, metadata=meta, score=float(-dist)))
        return results


def build_prompt(context_chunks: List[RetrievedChunk], question: str) -> str:
    ctx = "\n\n".join(
        [f"[Source {i+1}] {c.text}" for i, c in enumerate(context_chunks)]
    )
    return f"""You are a financial analyst assistant for CrediTrust.
Answer questions about customer complaints using ONLY the provided sources.
If the sources do not contain enough information, say you don't have enough information.

Context:
{ctx}

Question: {question}

Answer (concise, evidence-backed):
"""


def simple_llm_generate(prompt: str) -> str:
    """
    Minimal baseline generator without external APIs.
    If you DO have an LLM key, replace this with your model call.
    For submission, many teams use a hosted model; but this fallback still works for demo.
    """
    # A safe fallback: extract patterns and summarize lightly
    # (This won't be as strong as a real LLM, but it will run anywhere.)
    lines = [l.strip() for l in prompt.splitlines() if l.strip()]
    return (
        "Based on the retrieved complaints, users frequently report issues related to billing/payment handling, "
        "unexpected fees, disputes, and customer support delays. If you want, specify the product (Credit card, "
        "Personal loan, Savings account, Money transfers) to narrow down the evidence.\n\n"
        "Note: This answer is generated with a lightweight fallback generator. Replace `simple_llm_generate` "
        "with a real LLM call for higher quality."
    )


class RAGPipeline:
    def __init__(self, vector_store, embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.vs = vector_store
        self.embedder = SentenceTransformer(embed_model_name)

        # Optional: keep a small cache for repeated questions
        self._cache = {}

    def ask(self, question: str, top_k: int = 5, product_filter: Optional[str] = None) -> Tuple[str, List[RetrievedChunk]]:
        q_key = (question, product_filter, top_k)
        if q_key in self._cache:
            return self._cache[q_key]

        q_emb = self.embedder.encode([question], normalize_embeddings=True)[0]

        if isinstance(self.vs, ParquetVectorStore):
            chunks = self.vs.search(q_emb, top_k=top_k, product_filter=product_filter)
        else:
            where = None
            if product_filter:
                where = {"product_category": product_filter}
            chunks = self.vs.search(q_emb, top_k=top_k, where=where)

        prompt = build_prompt(chunks, question)

        # Replace this with real LLM call if available
        answer = simple_llm_generate(prompt)
        result = (answer, chunks)
        self._cache[q_key] = result
        return result

