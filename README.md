# ☕ Coffee Baristo RAG

A lightweight **Retrieval-Augmented Generation (RAG)** application built with Python and Ollama. Ask questions about café-related information and get context-aware answers using locally running AI models.

Instead of relying entirely on an LLM's general knowledge, this project retrieves relevant information from a custom Markdown-based knowledge base and uses it to generate grounded responses.

## ✨ Features

- **Local AI Models:** Uses Ollama to run embedding and language models locally.
- **Document-Based Knowledge Base:** Reads Markdown (`.md`) files from the `docs/` directory.
- **Text Embeddings:** Converts document chunks and user queries into numerical vectors.
- **Semantic Retrieval:** Uses cosine similarity to identify the most relevant document chunks.
- **Top-K Retrieval:** Retrieves the three most relevant chunks for each question.
- **Context-Aware Generation:** Passes retrieved information to the LLM to generate answers.
- **Grounded Responses:** Instructs the LLM to answer using retrieved context.
- **Fallback Handling:** Responds with "I don't know" when the answer isn't available in the supplied context.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| Ollama | Local model execution |
| NumPy | Vector operations and similarity calculations |
| Requests | Communication with Ollama API |
| nomic-embed-text | Text embedding model |
| qwen3:4b-instruct | Response generation |
| Markdown | Knowledge base documents |

## 🧠 How It Works

The application follows a simple RAG pipeline:

1. **Document Loading:** Reads Markdown files from the `docs/` directory.
2. **Chunking:** Splits documents into smaller text chunks.
3. **Embedding Generation:** Converts each chunk into a vector using `nomic-embed-text`.
4. **Query Processing:** Converts the user's question into an embedding.
5. **Semantic Search:** Calculates cosine similarity between the query vector and document vectors.
6. **Context Retrieval:** Selects the top three most relevant chunks.
7. **Response Generation:** Sends the retrieved context and question to `qwen3:4b-instruct`.
8. **Answer Output:** Displays the generated response in the terminal.

### RAG Architecture

```text
       Markdown Documents
          (docs/*.md)
               |
               v
        Text Chunking
               |
               v
      Ollama Embeddings
      (nomic-embed-text)
               |
               v
       Document Vectors
               |
               |
User Question  |
      |        |
      v        |
 Query Embedding
      |
      v
 Cosine Similarity
      |
      v
 Top-3 Relevant Chunks
      |
      v
  Retrieved Context
      |
      v
  Qwen LLM (Ollama)
      |
      v
  Contextual Answer
```

## 📁 Project Structure

```text
coffee_baristo_RAG/
│
├── docs/
│   └── *.md                 # Knowledge base documents
│
├── src/
│   └── rag/                 # Source package directory
│
├── rag.py                  # Main RAG implementation
├── requirements.txt        # Python dependencies
├── pyproject.toml           # Project configuration
├── uv.lock                  # Dependency lock file
├── .python-version          # Python version configuration
└── README.md
```

## ⚙️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Aniketroy2003/coffee_baristo_RAG.git

cd coffee_baristo_RAG
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

### 4. Install and Configure Ollama

Download and install [Ollama](https://ollama.com/).

Pull the required models:

```bash
ollama pull nomic-embed-text
```

```bash
ollama pull qwen3:4b-instruct
```

Ensure Ollama is running locally. The application communicates with its API at:

```text
http://localhost:11434
```

### 5. Add Knowledge Base Documents

Place your Markdown documents inside the `docs/` directory.

Example:

```text
docs/
├── menu.md
├── coffee_information.md
└── cafe_details.md
```

### 6. Run the Application

```bash
python rag.py
```

Once the document embeddings have been generated, you can start asking questions directly in the terminal.

## 🔍 Similarity Search

The application uses cosine similarity to compare the query embedding with document embeddings.

The similarity score is calculated as:

\[
\text{Similarity}(A,B) =
\frac{A \cdot B}{\|A\| \times \|B\|}
\]

The three highest-scoring chunks are retrieved and passed to the language model as context.

## 🎯 Project Objective

This project explores the fundamentals of building a local RAG system, including:

- Understanding text embeddings and vector representations.
- Implementing semantic retrieval.
- Working with locally hosted language models.
- Connecting retrieval pipelines with LLM-based generation.
- Reducing unsupported answers through context-grounded prompting.

