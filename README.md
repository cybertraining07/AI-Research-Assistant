# AI Research Assistant

A local Retrieval-Augmented Generation (RAG) application that allows users to upload research documents, ask questions about their contents, and receive AI-generated answers supported by retrieved source information.

The application uses a locally hosted language model through Ollama, semantic embeddings, JSON-based vector storage, FastAPI, and Streamlit.

## Project Overview

The AI Research Assistant is designed to make research documents easier to search and understand.

Users can upload PDF and TXT documents, ask natural-language questions, and receive answers generated using relevant passages retrieved from their uploaded documents.

The system also includes persistent conversation history, document management, automated tests, and separate retrieval and answer-quality evaluation scripts.

## Key Features

- **Document ingestion:** Upload PDF and TXT research documents.
- **Text extraction:** Extract readable content from uploaded files.
- **Text chunking:** Split documents into smaller passages for retrieval.
- **Semantic embeddings:** Generate document embeddings using Nomic.
- **Semantic search:** Retrieve relevant research passages using similarity scores.
- **RAG question answering:** Generate answers using retrieved document context.
- **Source attribution:** Display filenames and similarity scores for retrieved sources.
- **Local LLM inference:** Run Qwen 2.5 1.5B through Ollama.
- **Persistent chat history:** Save and restore previous conversations using JSON storage.
- **Document management:** View and delete indexed documents.
- **REST API:** Provide application functionality through FastAPI.
- **Web interface:** Interact with the application through Streamlit.
- **Evaluation scripts:** Measure retrieval performance and answer quality.
- **Automated tests:** Validate core functionality using pytest.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Ollama | Local LLM inference |
| Qwen 2.5 1.5B | Answer generation |
| Nomic Embeddings | Text embeddings |
| NumPy | Numerical operations |
| FastAPI | Backend API |
| Streamlit | User interface |
| JSON | Local data and conversation storage |
| pytest | Automated testing |
| PDF processing libraries | PDF text extraction |

## System Architecture

```mermaid
flowchart TD
    A["User"] --> B["Streamlit Interface"]
    B --> C["FastAPI Backend"]

    C --> D["Document Upload"]
    C --> E["Research Question"]

    D --> F["PDF / TXT Extraction"]
    F --> G["Text Chunking"]
    G --> H["Nomic Embeddings"]
    H --> I[("JSON Vector Store")]

    E --> J["Query Embedding"]
    J --> K["Semantic Retrieval"]
    I --> K

    K --> L["Retrieved Research Context"]
    L --> M["Ollama - Qwen 2.5 1.5B"]
    M --> N["Generated Answer"]
    N --> O["Source Attribution"]
    O --> B

    B --> P[("Persistent Chat History")]

    style A fill:#2563eb,color:#fff
    style M fill:#7c3aed,color:#fff
    style I fill:#047857,color:#fff
    style P fill:#047857,color:#fff
```

## How It Works

### 1. Document Ingestion

Users upload PDF or TXT research documents through the Streamlit interface.

The backend extracts the document text and divides it into smaller chunks.

### 2. Embedding Generation

The application generates numerical embeddings for each text chunk using the Nomic embedding model.

### 3. Vector Storage

The generated embeddings, document text, filenames, and chunk metadata are stored locally in JSON-based vector storage.

### 4. Semantic Retrieval

When a user submits a question, the application generates a query embedding and searches the stored document embeddings for relevant passages.

### 5. Answer Generation

The retrieved passages are provided as context to the Qwen 2.5 1.5B language model through Ollama.

The model is instructed to answer using the available research evidence and acknowledge when the documents do not contain enough information.

### 6. Source Attribution

The application returns the generated answer together with the filenames and similarity scores of the retrieved sources.

### 7. Conversation Persistence

Questions, generated answers, and source information are saved in JSON storage so previous conversations can be restored.

## Evaluation Results

The project includes separate retrieval and answer-quality evaluation scripts.

### Retrieval Evaluation

Four research questions were evaluated against two unique indexed research documents.

| Metric | Result |
|---|---:|
| Precision@1 | 100% |
| Precision@3 | 50% |
| Recall@3 | 100% |
| Mean Reciprocal Rank (MRR) | 1.0000 |

The expected source was ranked first for all four evaluation questions.

Precision@3 was 50% because each question had one expected relevant source among the two retrieved documents.

### Answer Quality and Abstention Evaluation

Five questions were used to evaluate answer correctness, source attribution, and the ability to abstain when the research evidence was insufficient.

| Evaluation metric | Result |
|---|---:|
| Answer correctness | 4/4 (100%) |
| Source attribution | 4/4 (100%) |
| Correct abstentions | 1/1 (100%) |
| Total automated checks | 9/9 (100%) |

The unanswerable question asked:

"What was the training time of the ResNet-50 model?"

The assistant correctly acknowledged that the available research passages did not contain this information.

**Evaluation limitation:** These results come from a small, controlled dataset. The abstention detector uses phrase matching, and the answer evaluation uses expected-answer matching. These results are useful development checks, not a comprehensive semantic hallucination or faithfulness assessment.

## Automated Tests

The project currently has eight passing pytest tests.

| Test area | Tests |
|---|---:|
| RAG functionality | 3 |
| Abstention detection | 3 |
| Evaluation dataset integrity | 2 |
| **Total** | **8 passed** |

Run the test suite:

```bash
pytest -v
```

## Project Structure

```text
AI-Research-Assistant/
│
├── app/
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py
│   │
│   ├── core/
│   │   └── chat_history.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_loader.py
│   │   ├── text_splitter.py
│   │   └── pipeline.py
│   │
│   ├── retrieval/
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   └── search.py
│   │
│   ├── llm/
│   │   ├── ollama_client.py
│   │   └── rag.py
│   │
│   ├── models/
│   │   └── schemas.py
│   │
│   └── streamlit_app.py
│
├── tests/
│   ├── test_rag.py
│   └── test_evaluation.py
│
├── data/
│   ├── documents/
│   └── evaluation_questions.json
│
├── scripts/
│   ├── evaluate_retrieval.py
│   ├── evaluate_answers.py
│   └── test_llm.py
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or newer
- Ollama
- Git
- Sufficient RAM for local model inference

The application was developed and tested using CPU-based inference.

### 1. Clone the Repository

```bash
git clone https://github.com/cybertraining07/AI-Research-Assistant.git
cd AI-Research-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Start Ollama

Install Ollama using the official instructions:

https://ollama.com/download

Pull the required models:

```bash
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

Ensure the Ollama service is running before starting the application.

### 5. Start the FastAPI Backend

```bash
uvicorn app.api.main:app --host 127.0.0.1 --port 8003
```

API documentation:

http://127.0.0.1:8003/docs

### 6. Start the Streamlit Interface

Open a second terminal, activate the virtual environment, navigate to the project directory, and run:

```bash
streamlit run app/streamlit_app.py --server.port 8501
```

Open the application:

http://127.0.0.1:8501

## Running the Evaluations

### Retrieval Evaluation

```bash
python scripts/evaluate_retrieval.py
```

### Answer-Quality Evaluation

```bash
python scripts/evaluate_answers.py
```

### Automated Tests

```bash
pytest -v
```

## Current Limitations

- The evaluation dataset is small and intended for development testing.
- Answer correctness is measured using expected-answer phrase matching.
- Abstention detection uses predefined phrase matching rather than semantic evaluation.
- The current vector store uses local JSON storage and is not designed for large-scale production workloads.
- Local LLM inference is CPU-based and may have higher response latency.
- The system does not yet provide a comprehensive semantic faithfulness or hallucination benchmark.

## Future Improvements

- Expand the evaluation dataset with more research questions and documents.
- Introduce semantic answer evaluation and faithfulness metrics.
- Improve retrieval with reranking and more advanced chunking strategies.
- Add user authentication and access controls.
- Improve document management and metadata filtering.
- Add Docker deployment and production monitoring.
- Explore more efficient local language models.
- Add application screenshots and a demonstration video.

## Skills Demonstrated

- Python application development
- Retrieval-Augmented Generation (RAG)
- Large Language Model integration with Ollama
- Text embeddings and semantic search
- PDF and text document processing
- FastAPI backend development
- Streamlit interface development
- JSON-based persistent storage
- Automated testing with pytest
- Retrieval and answer-quality evaluation
- Error handling and application debugging

## Author

**Mukaila Owowole**

AI Annotation Professional | AI/ML Research Projects | Python Development

GitHub: https://github.com/cybertraining07

## Repository

https://github.com/cybertraining07/AI-Research-Assistant


---

## Application Screenshots

### 1. Main Dashboard

The main interface of the AI Research Assistant, showing the application dashboard and available features.

![AI Research Assistant Dashboard](docs/screenshots/dashboard.png)

### 2. Document Management

The document management interface, demonstrating document upload and management.

![Document Management](docs/screenshots/document-management.png)

### 3. Research Answer and Retrieved Sources

Example of a research question answered using retrieval-augmented generation (RAG), with retrieved source documents displayed.

![Research Answer](docs/screenshots/research-answer.png)
