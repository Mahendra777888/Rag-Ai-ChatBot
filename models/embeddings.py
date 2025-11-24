import numpy as np
from langchain_openai import OpenAIEmbeddings

class EmbeddingModel:

    def __init__(self, model_name="text-embedding-3-large"):
        try:
            self.model = OpenAIEmbeddings(model=model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to load OpenAI embeddings: {e}")

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        return vectors / norms

    def embed_text(self, text: str) -> np.ndarray:
        vec = self.model.embed_query(text)
        vec = np.array(vec, dtype=np.float32).reshape(1, -1)
        return self._normalize(vec)[0]

    def embed_documents(self, docs: list) -> np.ndarray:
        vecs = self.model.embed_documents(docs)
        vecs = np.array(vecs, dtype=np.float32)
        return self._normalize(vecs)
