
import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(ROOT_DIR, "data")
ARTIFACTS_DIR = os.path.join(ROOT_DIR, "artifacts")

PDF_PATH = os.path.join(DATA_DIR, "Clinical_Cardiology.pdf")
CHUNKS_PATH = os.path.join(ARTIFACTS_DIR, "chunks.jsonl")
FAISS_INDEX_PATH = os.path.join(ARTIFACTS_DIR, "vectors.faiss")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

MIN_SIMILARITY = 0.40  
TOP_K = 5

EMBEDDING_MODEL = "text-embedding-3-large"   
LLM_MODEL = "gemini-2.5-flash"
LLM_TEMPERATURE = 0.2

ENABLE_WEBSEARCH = True
MAX_WEB_RESULTS = 5
