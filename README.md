# RAG Knowledge Assistant

A local-first Retrieval-Augmented Generation (RAG) application that enables users to interact with their own knowledge base through natural language questions.

The application retrieves relevant information from user-provided documents and generates context-aware responses using a locally hosted Large Language Model (LLM).

## Overview

The RAG Knowledge Assistant combines document processing, semantic search, and Large Language Models to provide accurate, context-grounded answers.

Instead of relying entirely on the LLM's pretrained knowledge, the system retrieves relevant document chunks and uses them as context when generating responses.

## Key Features

- **Document Ingestion:** Loads and processes Markdown documents from a configurable knowledge-base directory.
- **Text Chunking:** Splits documents into smaller chunks for efficient retrieval.
- **Vector Database:** Stores document embeddings using ChromaDB.
- **Semantic Retrieval:** Retrieves relevant document chunks based on user queries.
- **MMR Retrieval:** Uses Maximal Marginal Relevance to improve retrieval diversity.
- **Context-Grounded Responses:** Generates answers using retrieved document context.
- **Source References:** Provides source information to support generated answers.
- **Clarification Workflow:** Supports clarification when user queries require additional context.
- **Local LLM Integration:** Uses Ollama to run language models locally.
- **Interactive Interface:** Provides a Streamlit-based chat interface.
- **CLI Support:** Supports command-line interaction.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM Framework | LangChain |
| Language Model Runtime | Ollama |
| Vector Database | ChromaDB |
| Embeddings | Ollama Embeddings |
| User Interface | Streamlit |
| Intent Storage | SQLite |
| Testing | Pytest |

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Streamlit / CLI Interface]
    B --> C[Query Processing]
    C --> D[Vector Database - ChromaDB]
    D --> E[Semantic Retrieval]
    E --> F[Relevant Document Chunks]
    F --> G[LLM - Ollama]
    G --> H[Context-Grounded Response]
    H --> I[Answer with Source References]
```

## Project Structure

```text
rag-internal-assistant/
│
├── app.py
├── rag_core.py
├── ingest.py
├── clarify.py
├── cli_chat.py
├── db_utils.py
│
├── data/
│   └── README.md
│
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── .gitignore
└── README.md
```

*The structure above represents the main project components. Update it if the final repository contains additional or differently named files.*

## Prerequisites

- Python 3.10 or later
- Ollama
- Git

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd rag-internal-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For development and testing:

```bash
pip install -r requirements-dev.txt
```

### 4. Install and configure Ollama

Download and install Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Ensure the Ollama service is running before starting the application.

## Add Your Own Documents

The application uses a configurable directory to load Markdown documents.

1. Place your `.md` files inside the configured data directory.
2. Run the ingestion script to process the documents.
3. The application generates embeddings and stores them in ChromaDB.
4. Start asking questions through the chat interface.

**Note:** The repository intentionally does not include private knowledge-base documents, company data, generated vector databases, or conversation records. Users must provide their own documents.

## Run the Application

### 1. Ingest documents

```bash
python ingest.py
```

### 2. Start the Streamlit application

```bash
streamlit run app.py
```

### 3. Command-line interface

```bash
python cli_chat.py
```

## Testing

Run the test suite using:

```bash
pytest
```

## Configuration

The application supports environment-based configuration for parameters such as:

- Ollama server URL
- LLM model
- Embedding model
- ChromaDB storage directory
- Document directory
- Retrieval count
- Retrieval fetch count

Refer to the configuration variables in the source code before changing these settings.

## Privacy and Security

- The application is designed to support local LLM execution through Ollama.
- Private documents are not included in this public repository.
- Generated vector database files and local conversation databases should remain outside version control.
- No real API credentials, access tokens, or private configuration files should be committed.
- Users are responsible for ensuring that their own documents are appropriate to process.

## Limitations

- Answer quality depends on the quality and relevance of the uploaded knowledge-base documents.
- The application requires a running Ollama service and compatible models.
- Retrieval performance depends on document chunking, embeddings, and retrieval configuration.
- The application may not answer questions when relevant information is unavailable in the knowledge base.

## Future Improvements

- Support for PDF and DOCX document ingestion.
- Improved retrieval evaluation and benchmarking.
- Advanced reranking strategies.
- Additional vector database integrations.
- Authentication and multi-user support.
- Docker-based deployment.

## License

This project is published for learning, demonstration, and portfolio purposes.

A formal open-source license can be added after confirming the licensing rights of all project components and dependencies.