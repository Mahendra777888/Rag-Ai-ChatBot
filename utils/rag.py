import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import json
import faiss
import numpy as np

from models.embeddings import EmbeddingModel
from config.config import (
    CHUNKS_PATH,
    FAISS_INDEX_PATH,
    EMBEDDING_MODEL,
    MIN_SIMILARITY,
    TOP_K
)

class RAGPipeline:
    def __init__(
        self,
        chunks_path: str = CHUNKS_PATH,
        index_path: str = FAISS_INDEX_PATH,
        embedding_model: str = EMBEDDING_MODEL,
        recreate_index: bool = False):
        
        self.chunks_path = chunks_path
        self.index_path = index_path
        self.embedder = EmbeddingModel(model_name=embedding_model)
        self.chunks = self._load_chunks()

        if recreate_index or (not os.path.exists(self.index_path)):
            self.index = self._create_faiss_index()
        else:
            try:
                self.index = self._load_faiss_index()
            except Exception:
                self.index = self._create_faiss_index()

    def _load_chunks(self):
        if not os.path.exists(self.chunks_path):
            raise FileNotFoundError(
                f"Chunks not found: {self.chunks_path}. Run pdf_ingest first."
            )

        data = []
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line))
        return data

    def _create_faiss_index(self):
        print("Creating FAISS index...")

        texts = [c["text"] for c in self.chunks]
        embeddings = self.embedder.embed_documents(texts)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)

        index.add(embeddings.astype(np.float32))

        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(index, self.index_path)

        print(f"FAISS index saved → {self.index_path}")
        return index

    def _load_faiss_index(self):
        print("Loading existing FAISS index...")
        return faiss.read_index(self.index_path)

    def retrieve(self, query: str, top_k: int = TOP_K):
        qvec = self.embedder.embed_text(query).astype(np.float32).reshape(1, -1)

        distances, indices = self.index.search(qvec, top_k)

        results = []
        for idx, sim in zip(indices[0], distances[0]):
            if idx < 0:
                continue

            chunk = self.chunks[idx]
            results.append({
                "text": chunk["text"],
                "page": chunk.get("page"),
                "chunk_index": chunk.get("chunk_index"),
                "sim": float(sim)
            })

        results = sorted(results, key=lambda x: x["sim"], reverse=True)

        return results

    def build_context(self, query: str, retrieved_chunks: list):
        ctx_parts = []
        for c in retrieved_chunks:
            excerpt = c["text"][:1200]
            ctx_parts.append(f"[Page {c.get('page')}] (sim={c.get('sim'):.3f})\n{excerpt}")

        context_text = "\n\n---\n\n".join(ctx_parts)

        prompt = f"""
You are a clinical assistant. Use ONLY the context below to answer the user's question.
If the context does not fully answer the question, start with:
"Partial / uncertain —"
and provide the best possible answer using the context.

Do NOT hallucinate or add information not in the context.

Context:
{context_text}

User question: {query}

Answer:
"""
        return prompt
