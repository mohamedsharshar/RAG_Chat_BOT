# Khotwa Training Center — Arabic RAG Chatbot (From Scratch)

An end-to-end **Retrieval-Augmented Generation (RAG)** chatbot built from scratch in Google Colab without orchestration frameworks (no LangChain/LlamaIndex). It ingests Arabic PDF documents, indexes them in **Qdrant Cloud** using **BGE-M3** embeddings, and generates grounded Arabic answers with page citations using **Qwen3-4B-Instruct** (4-bit quantized) via a **Gradio** chat interface.

---

## Demo & Screenshots

### 1. PDF Upload & Indexing in Gradio
Uploading an Arabic PDF (`دليل_RAG_المحدث_الكامل.pdf`), indexing its chunks into Qdrant Cloud, and displaying indexing stats (chunks count & Document ID):

![Gradio PDF Upload and Indexing](./app1.png)

### 2. Arabic Q&A with Retrieved Qdrant Sources
Asking a question in Arabic and receiving a grounded answer with page-level source citations from Qdrant:

![Gradio Arabic Chat and Sources](./app2.png)

---

## Architecture & Pipeline

1. **PDF Ingestion (`PyMuPDF`)**
   - Uploads a PDF in Google Colab and extracts text page by page while preserving page numbers.
2. **Text Cleaning & Chunking**
   - Strips directional Unicode marks (`\u200f`, `\u200e`) and normalizes whitespace/newlines.
   - Splits each page into overlapping word-based chunks (`chunk_size=100` words, `overlap=20` words) with `page_X_chunk_Y` IDs.
3. **Multilingual Embeddings (`BAAI/bge-m3`)**
   - Encodes chunks into 1024-dimensional normalized vectors on GPU/CPU using `sentence-transformers`.
4. **Vector Store & Hybrid Search (`Qdrant Cloud`)**
   - Creates a `khotwa_training_center` collection (`size=1024`, `Distance.COSINE`) and a multilingual **BM25** full-text payload index (`TokenizerType.MULTILINGUAL`, `scoring=True`) on the `text` field.
   - Upserts chunk vectors with payload metadata (`chunk_id`, `page`, `text`, `source`).
   - Combines **Dense Semantic Search** (`BGE-M3`) and **BM25 Keyword Search** (`models.TextQuery`) using **Reciprocal Rank Fusion (`models.RrfQuery`)** via `prefetch` (`get_hybrid_candidates`, `candidate_k=7`).
5. **Cross-Encoder Reranking (`BAAI/bge-reranker-v2-m3`)**
   - Loads `BAAI/bge-reranker-v2-m3` via `sentence_transformers.CrossEncoder` (`device="cpu"`, `max_length=512`) to preserve GPU VRAM for `BGE-M3` and `Qwen3-4B`.
   - Scores `(question, chunk)` pairs (`rerank_candidates`) and selects the top-3 most relevant chunks before generation, with `inspect_reranking` to compare RRF vs. Reranker rankings.
6. **Conversation Memory & Question Rewriting**
   - Extracts text cleanly from both modern Gradio block-formatted messages and legacy tuple history (`extract_message_text`, `format_history`).
   - Rewrites follow-up questions into standalone queries using `Qwen3-4B-Instruct` (`rewrite_question_with_history`) before vector retrieval.
7. **LLM Generation (`Qwen/Qwen3-4B-Instruct-2507`)**
   - Loads the model in 4-bit NF4 quantization (`bitsandbytes`) for T4 GPU compatibility.
   - Uses a strict Arabic `SYSTEM_PROMPT` instructing the model to answer only from retrieved context, cite page numbers, avoid hallucinations, and resist prompt injection.
8. **Interactive UI (`Gradio`)**
   - `gr.ChatInterface` titled **"مساعد مركز خطوة الذكي"** with context-aware follow-up handling and page-level source citations.

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **PDF Parsing** | `PyMuPDF` (`fitz`) |
| **Embeddings** | `BAAI/bge-m3` via `sentence-transformers` |
| **Reranker** | `BAAI/bge-reranker-v2-m3` (`CrossEncoder`) |
| **Vector Database & Search** | `qdrant-client` (Qdrant Cloud: Dense Cosine + BM25 Full-Text + RRF Fusion) |
| **LLM** | `Qwen/Qwen3-4B-Instruct-2507` (`transformers`, `accelerate`, `bitsandbytes`) |
| **UI** | `gradio` |
| **Runtime** | Google Colab (Tesla T4 GPU) |

---

## Prerequisites & Setup

1. **Google Colab** with **T4 GPU** enabled (`Runtime -> Change runtime type -> T4 GPU`).
2. **Qdrant Cloud** cluster URL and API key.
3. Add the following keys to **Colab Secrets** (`userdata`):
   - `QDRANT_URL`
   - `QDRANT_API_KEY`

---

## How to Run

1. Open [`RAG_Project_From_Scratch.ipynb`](./RAG_Project_From_Scratch.ipynb) in Google Colab.
2. Run the cells sequentially:
   - Install dependencies (`pymupdf`, `sentence-transformers`, `qdrant-client`, `transformers>=4.51.0`, `accelerate`, `bitsandbytes`, `gradio`).
   - Upload your Arabic PDF guide when prompted.
   - Generate embeddings and upsert them into Qdrant.
   - Create the multilingual BM25 full-text payload index on `"text"` and optionally benchmark **Dense vs. BM25 vs. Hybrid (RRF)** via `compare_search_methods`.
   - Load `Qwen3-4B-Instruct-2507`, load the `BAAI/bge-reranker-v2-m3` Cross-Encoder (`inspect_reranking`), run `hybrid_test_questions`, and launch the Gradio chat interface (`share=True`).

---

## Roadmap / Potential Improvements

- **Semantic / Recursive Chunking**: Split by paragraphs/sentences instead of fixed word counts to avoid cutting sentences mid-thought.
- **Score Thresholding**: Add a minimum similarity/reranker threshold to filter out irrelevant chunks before LLM generation.
- **Idempotent Upserts**: Use deterministic UUIDs/hashes for point IDs instead of sequential integers (`1..N`) to avoid overwriting chunks when indexing multiple PDFs.
