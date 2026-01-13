import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

from .config import PATHS
from .utils import word_count


def stratified_sample(df: pd.DataFrame, n_total: int = 12000, seed: int = 42) -> pd.DataFrame:
    """
    Proportional stratified sample by product.
    """
    df = df.copy()
    df["product"] = df["product"].astype(str)

    counts = df["product"].value_counts()
    total = len(df)

    parts = []
    for prod, c in counts.items():
        n = max(1, int(round((c / total) * n_total)))
        parts.append(df[df["product"] == prod].sample(n=min(n, c), random_state=seed))
    sample_df = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Trim if slightly over
    if len(sample_df) > n_total:
        sample_df = sample_df.sample(n_total, random_state=seed).reset_index(drop=True)
    return sample_df


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """
    Simple character-based chunker matching the given spec.
    """
    text = text or ""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def build_sample_chroma(
    filtered_csv_path=None,
    persist_dir=None,
    n_total: int = 12000,
    chunk_size: int = 500,
    overlap: int = 50,
):
    if filtered_csv_path is None:
        filtered_csv_path = PATHS.DATA_PROCESSED / "filtered_complaints.csv"
    if persist_dir is None:
        persist_dir = PATHS.VECTOR_STORE / "sample_chroma"

    df = pd.read_csv(filtered_csv_path)
    sample_df = stratified_sample(df, n_total=n_total)

    print("Sample size:", len(sample_df))
    print("Sample product distribution:\n", sample_df["product"].value_counts())

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(name="complaints_sample")

    ids = []
    docs = []
    metas = []

    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df)):
        complaint_id = str(row["complaint_id"])
        product = row["product"]
        narrative = row["clean_narrative"]

        chunks = chunk_text(narrative, chunk_size=chunk_size, overlap=overlap)
        total_chunks = len(chunks)

        for i, ch in enumerate(chunks):
            doc_id = f"{complaint_id}_{i}"
            ids.append(doc_id)
            docs.append(ch)
            metas.append({
                "complaint_id": complaint_id,
                "product": product,
                "chunk_index": i,
                "total_chunks": total_chunks,
            })

    # Embed in batches
    batch_size = 256
    for i in tqdm(range(0, len(docs), batch_size), desc="Embedding"):
        batch_docs = docs[i:i+batch_size]
        emb = model.encode(batch_docs, show_progress_bar=False, normalize_embeddings=True)
        collection.add(
            ids=ids[i:i+batch_size],
            documents=batch_docs,
            metadatas=metas[i:i+batch_size],
            embeddings=emb.tolist(),
        )

    print(f"Saved sample Chroma vector store to: {persist_dir}")


if __name__ == "__main__":
    build_sample_chroma(n_total=12000, chunk_size=500, overlap=50)

