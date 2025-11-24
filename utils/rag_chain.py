import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.rag import RAGPipeline
from utils.web_search import WebSearch
from models.llm import LLMWrapper
from config.config import MIN_SIMILARITY, TOP_K


class RAGChain:
    def __init__(self, mode="concise"):
        self.mode = mode
        self.rag = RAGPipeline()
        self.llm = LLMWrapper()
        self.web = WebSearch(mode=mode)    
        self.min_similarity = MIN_SIMILARITY

    def answer(self, query: str):
        retrieved = self.rag.retrieve(query, top_k=TOP_K)
        if not retrieved:
            print("No chunks retrieved, Using Web Search")
            web_answer = self.web.query(query)
            return {"answer": web_answer, "sources": "WEB_SEARCH"}
        max_sim = max([c["sim"] for c in retrieved])
  
        if max_sim < self.min_similarity:
            print("Similarity too low, Using Web Search")
            web_answer = self.web.query(query)
            return {"answer": web_answer, "sources": "WEB_SEARCH"}

        rag_prompt = self.rag.build_context(query, retrieved)
        answer = self.llm.invoke(rag_prompt, mode=self.mode, raw=True)
        return {
            "answer": answer,
            "sources": [
                {"page": c["page"], "sim": c["sim"]} for c in retrieved
            ]
        }

if __name__ == "__main__":
    chain = RAGChain(mode="detailed")
    q = "What are the clinical features of atrial fibrillation?"
    res = chain.answer(q)
    print("\nANSWER:\n", res["answer"])
    print("\nSOURCES:\n", res["sources"])
