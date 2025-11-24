# RAG AI Chatbot – Clinical Cardiology Assistant

A **Retrieval-Augmented Generation (RAG)** chatbot for cardiology questions.
It first searches a **Clinical Cardiology PDF** and, if necessary, falls back to **web search** to provide accurate, structured medical answers.

---

## Features

- **PDF Knowledge Base**: Retrieves context from a Clinical Cardiology PDF.
- **FAISS Vector Search**: Uses embeddings to find relevant content.
- **RAG Pipeline**: Combines retrieved context with a generative LLM for precise answers.
- **Web Fallback**: Automatically queries web sources if PDF content is insufficient.
- **Response Modes**:
  - **Concise**: Short, informative paragraphs (4–6 sentences).
  - **Detailed**: Structured, in-depth explanations with section headers and bullet points.
- **Streamlit UI**: Interactive web interface for easy question answering.

---

## Project Structure

project_root/
│

├── app.py # Streamlit web app

├── config/

│ └── config.py # Configuration settings

├── models/

│ ├── llm.py # LLM wrapper

│ └── embeddings.py # Embedding model

├── utils/

│ ├── pdf_ingest.py # PDF text extraction and chunking

│ ├── rag_chain.py # RAG integration pipeline

│ ├── rag.py # FAISS vector store and retrieval

│ └── web_search.py # Web search integration

├── data/

│ └── Clinical_Cardiology.pdf

├── artifacts/

│ ├── chunks.jsonl # Chunked PDF data

│ └── vectors.faiss # FAISS index

└── README.md

---

## Installation

1. Clone the repository:

- git clone https://github.com/yourusername/rag-cardiology-chatbot.git
- cd rag-cardiology-chatbot
- Create and activate a virtual environment:
- python -m venv venv
- venv\Scripts\activate

**Install dependencies:**

- pip install -r requirements.txt
- Add environment variables:
- Create a .env file in the root directory:

GOOGLE_API_KEY=your_google_api_key_here

**Usage**

Ingest PDF and create chunks:

python utils/pdf_ingest.py
Run the Streamlit app:
streamlit run app.py

Open the app in your browser at http://localhost:8501
Enter a cardiology question.
Choose Concise or Detailed response.
Click Search to get answers.

**Dependencies**

Streamlit
LangChain
FAISS
pypdf
numpy
python-dotenv

**How it works**

PDF Processing: Extracts text, cleans, and chunks it into overlapping segments.

Vectorization: Embeds chunks using OpenAI embeddings (text-embedding-3-large).

FAISS Indexing: Stores embeddings for efficient similarity search.

**RAG Query:**

Retrieves relevant chunks based on query similarity.
If similarity is low, performs web search.
Uses LLM (gemini-2.5-flash) to generate the final answer with the requested format.

**Response Modes:**

Concise: 4–6 sentence paragraphs.
Detailed: Structured sections with bullet points.

**License**

MIT License © 2025 Baguthu Mahendra

Notes
Ensure GOOGLE_API_KEY is valid for web search and LLM API access.
PDF and FAISS index should be preprocessed before running queries.
Adjust CHUNK_SIZE and CHUNK_OVERLAP in config/config.py for optimal retrieval performance.



