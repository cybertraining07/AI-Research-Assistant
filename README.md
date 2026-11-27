# AI Research Assistant

A local Retrieval-Augmented Generation (RAG) application that allows users to upload research documents, ask questions about their contents, and receive AI-generated answers supported by retrieved source information.

The application uses a locally hosted language model through Ollama, semantic embeddings, JSON-based vector storage, FastAPI, and Streamlit.

## Project Overview

The AI Research Assistant is designed to make research documents easier to search and understand.

Users can upload PDF and TXT documents, ask natural-language questions, and receive answers generated using relevant passages retrieved from their uploaded documents.

The system also includes persistent conversation history, document management, automated tests, retrieval evaluation, answer-quality evaluation, and an experimental evidence-based faithfulness evaluator.

## Key Features

- **Document ingestion:** Upload PDF and TXT research documents.
- **Text extraction:** Extract readable content from uploaded files.
- **Text chunking:** Split documents into smaller passages for retrieval.
- **Semantic embeddings:** Generate document embeddings using Nomic.
- **Semantic search:** Retrieve relevant research passages using similarity scores.
- **RAG question answering:** Generate answers using retrieved document context.
- **Source attribution:** Display filenames and similarity scores for retrieved sources.
- **Local LLM inference:** Run Qwen 2.5 1.5B through Ollama.
- **Faithfulness evaluation:** Examine generated factual claims against retrieved research evidence.
- **Evidence quotation validation:** Check whether supporting quotations actually appear in retrieved passages.
- **Persistent chat history:** Save and restore previous conversations using JSON storage.
- **Document management:** View and delete indexed documents.
- **REST API:** Provide application functionality through FastAPI.
- **Web interface:** Interact with the application through Streamlit.
- **Retrieval evaluation:** Measure document retrieval performance.
- **Answer evaluation:** Evaluate expected-answer matching, source attribution, and abstention.
- **Automated tests:** Validate core functionality using pytest.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Ollama | Local LLM inference |
| Qwen 2.5 1.5B | Answer generation and assisted evaluation |
| Nomic Embeddings | Text embeddings |
| NumPy | Numerical operations |
| FastAPI | Backend API |
| Streamlit | User interface |
| JSON | Local data and conversation storage |
| pytest | Automated testing |
| HTTPX | HTTP communication |
| PDF processing libraries | PDF text extraction |

## System Architecture

```mermaid
flowchart TD
    A["User"] --> B["Streamlit Interface"]
    B --> C["FastAPI Backend"]

    C --> D["Document Upload"]
    C --> E["Research Question"]

    D --> F["Document Loader"]
    F --> G["Text Splitter"]
    G --> H["Nomic Embeddings"]
    H --> I["JSON Vector Store"]

    E --> J["Query Embedding"]
    J --> K["Semantic Retrieval"]
    I --> K

    K --> L["Retrieved Research Context"]
    L --> M["Ollama / Qwen 2.5 1.5B"]
    M --> N["Generated Answer"]
    N --> O["Source Attribution"]

    N --> P["Faithfulness Evaluator"]
    L --> P
    P --> Q["Claim Verification Results"]

    N --> R["Persistent Chat History"]
```

## How It Works

### 1. Document Upload

Users upload PDF or TXT research documents through the Streamlit interface.

The application sends uploaded documents to the FastAPI backend for processing.

### 2. Text Extraction

The document loader extracts readable text from uploaded documents.

### 3. Text Chunking

Extracted text is divided into smaller passages using configurable chunk sizes and overlap.

This allows the retrieval system to identify relevant sections rather than processing entire documents as a single block.

### 4. Embedding Generation

The application generates semantic embeddings using the `nomic-embed-text` model through Ollama.

### 5. Vector Storage

Document passages, source filenames, chunk information, and embeddings are stored in a local JSON-based vector store.

Previously indexed chunks belonging to an updated document are replaced to prevent duplicate indexing.

### 6. Semantic Retrieval

When a user submits a research question, the application generates a query embedding and compares it with stored document embeddings using cosine similarity.

The most relevant passages are returned as research context.

### 7. Answer Generation

Retrieved passages are passed to Qwen 2.5 1.5B through Ollama.

The model generates an answer using the retrieved research evidence.

The RAG prompt instructs the model not to invent information and to identify the source filenames.

### 8. Source Attribution

The application returns the generated answer together with the filenames and similarity scores of the retrieved sources.

### 9. Conversation Persistence

Questions, generated answers, and source information are saved in JSON storage so previous conversations can be restored.

### 10. Faithfulness Evaluation

The faithfulness evaluator examines factual claims in generated answers against retrieved research passages.

It evaluates individual sentences and uses three verdict categories:

- **Supported:** The retrieved evidence directly confirms the claim.
- **Unsupported:** The retrieved evidence directly contradicts the claim.
- **Uncertain:** The available evidence is insufficient to verify the claim.

For supported claims, the evaluator requests an evidence quotation and checks whether that quotation appears in the retrieved passages.

If the quotation cannot be verified, the claim is downgraded to uncertain.

## Evaluation Results

The project includes separate retrieval, answer-quality, abstention, and faithfulness evaluation components.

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

> What was the training time of the ResNet-50 model?

The assistant correctly acknowledged that the available research passages did not contain this information.

### Evidence-Based Faithfulness Evaluation

The project includes an LLM-assisted faithfulness evaluator implemented in:

`app/llm/faithfulness.py`

The evaluator uses sentence-level processing, factual claim extraction, evidence quotation requirements, and quotation matching against retrieved research passages.

Three controlled real-model scenarios were tested using the local Qwen 2.5 1.5B model.

#### Real-model evaluation results

| Test scenario | Expected verdict | Observed verdict |
|---|---|---|
| Correct ResNet-50 accuracy claim (89.96%) | Supported | Supported |
| Fabricated training duration and GPU details | Uncertain | Uncertain |
| Contradictory accuracy claim (65.2%) | Unsupported | Unsupported |

#### Faithfulness scores

| Scenario | Score | Supported | Uncertain | Unsupported |
|---|---:|---:|---:|---:|
| Correct research answer | 1.00 | 1 | 0 | 0 |
| Fabricated training details | 0.50 | 1 | 1 | 0 |
| Contradictory accuracy | 0.00 | 0 | 0 | 1 |

The fabricated answer included the statement:

> The model was trained for 500 hours using 8 GPUs.

The evaluator did not accept this claim as supported because its proposed evidence quotation could not be found in the retrieved research passages.

The contradiction test used an incorrect accuracy claim of 65.2%, while the research evidence reported 89.96%. The evaluator classified the claim as unsupported.

**Important evaluation limitations:** These are three controlled real-model examples, not a comprehensive benchmark. The evaluator relies on a small local language model and may still omit claims, misclassify evidence, or generate inaccurate explanations. Exact quotation matching confirms that a quotation exists in the retrieved text, but does not prove that it logically supports the claim. The faithfulness score is a supported-claim ratio, not a calibrated probability of correctness.

### Evaluation Limitations

The retrieval and answer-quality results also come from a small, controlled dataset.

- Retrieval evaluation uses only two indexed research documents.
- Answer correctness uses expected-answer matching.
- Abstention evaluation uses phrase-based detection.
- Faithfulness evaluation relies on an LLM-as-judge approach.
- The current faithfulness tests cover only three controlled real-model scenarios.

These results are development and portfolio evaluation checks, not comprehensive evidence of production-level reliability.

## Automated Tests

The project currently has 14 passing pytest tests.

| Test area | Tests |
|---|---:|
| RAG functionality | 3 |
| Abstention and evaluation dataset | 5 |
| Faithfulness evaluation | 6 |
| **Total** | **14 passed** |

The faithfulness tests cover:

- JSON response extraction.
- Markdown-fenced JSON extraction.
- Faithfulness score calculation.
- Empty answer validation.
- Empty evidence validation.
- Invalid verdict rejection.

Run the complete test suite:

```bash
python -m pytest -v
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
│   │   ├── rag.py
│   │   └── faithfulness.py
│   │
│   ├── models/
│   │   └── schemas.py
│   │
│   └── streamlit_app.py
│
├── tests/
│   ├── test_rag.py
│   ├── test_evaluation.py
│   └── test_faithfulness.py
│
├── data/
│   ├── documents/
│   ├── vector_store.json
│   ├── vector_store_backup.json
│   ├── evaluation_questions.json
│   └── chat_history.json
│
├── scripts/
│   ├── evaluate_retrieval.py
│   ├── evaluate_answers.py
│   └── test_llm.py
│
├── docs/
│   └── screenshots/
│       ├── dashboard.png
│       ├── document-management.png
│       └── research-answer.png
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

- Python 3.10 or newer.
- Ollama.
- Git.
- Sufficient memory for local CPU-based model inference.

The application was developed and tested using Python 3.14.10 on Kali Linux with CPU inference.

### 1. Clone the repository

```bash
git clone https://github.com/cybertraining07/AI-Research-Assistant.git
```

```bash
cd AI-Research-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Install Ollama using the official instructions:

https://ollama.com/download

Start the Ollama service if it is not already running.

### 5. Download the required models

```bash
ollama pull qwen2.5:1.5b
```

```bash
ollama pull nomic-embed-text
```

Confirm the models are available:

```bash
ollama list
```

## Running the Application

The backend API and Streamlit interface run separately.

### 1. Start the FastAPI backend

From the project root, activate the virtual environment and run:

```bash
uvicorn app.api.main:app --host 127.0.0.1 --port 8003
```

API documentation:

http://127.0.0.1:8003/docs

### 2. Start the Streamlit interface

Open a second terminal, enter the project directory, activate the virtual environment, and run:

```bash
streamlit run app/streamlit_app.py
```

Streamlit interface:

http://127.0.0.1:8501

### 3. Use the application

1. Open the Streamlit interface.
2. Upload a PDF or TXT research document.
3. Wait for document processing and embedding generation.
4. Enter a research question.
5. Review the generated answer.
6. Inspect the retrieved source filenames and similarity scores.
7. Review previous conversations using persistent chat history.

## Running Evaluations

Run retrieval evaluation:

```bash
python scripts/evaluate_retrieval.py
```

Run answer-quality evaluation:

```bash
python scripts/evaluate_answers.py
```

Run automated tests:

```bash
python -m pytest -v
```

## Current Limitations

- Local JSON storage is suitable for this prototype but is not designed for large-scale concurrent workloads.
- The application uses a small local language model, which can produce incorrect or incomplete answers.
- CPU-based inference can be slower than GPU-based inference.
- Retrieval evaluation currently uses a small document collection.
- Faithfulness evaluation depends on an LLM evaluator and is not guaranteed to detect every hallucination.
- Exact evidence quotation matching does not establish logical entailment.
- The application has not undergone comprehensive production security, scalability, or performance testing.

## Future Improvements

- Expand the research evaluation dataset.
- Introduce human-labelled faithfulness benchmarks.
- Improve claim extraction and evidence entailment validation.
- Add more robust retrieval metrics and ranking comparisons.
- Evaluate different embedding models and language models.
- Introduce a persistent database or dedicated vector database.
- Add authentication and role-based access control.
- Improve document processing and support additional file formats.
- Add structured monitoring and evaluation reports.

## Skills Demonstrated

This project demonstrates practical experience with:

- Python application development.
- Retrieval-Augmented Generation (RAG).
- Large Language Model integration.
- Local LLM deployment using Ollama.
- Semantic embeddings and similarity search.
- Document processing and text chunking.
- REST API development using FastAPI.
- Streamlit application development.
- JSON-based data persistence.
- Automated testing with pytest.
- Retrieval and answer-quality evaluation.
- LLM-assisted faithfulness evaluation.
- Evidence verification and hallucination detection.
- Git and GitHub project management.

## Author

**Mukaila Owowole**

GitHub: https://github.com/cybertraining07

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
