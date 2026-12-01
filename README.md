$readme = @'
# DocRagAPI

Local Retrieval-Augmented Generation (RAG) REST API built with **.NET 11**, **Microsoft Semantic Kernel**, and **Ollama** (`llama3.2:3b` for grounded answer generation and `nomic-embed-text` for dense vector embeddings).

## Features

- **Text Chunking (`TextChunker`):** Splits documents into overlapping character-bounded chunks with parameter validation.
- **Local Embeddings & Cosine Similarity (`VectorStoreService`):** Generates embeddings via `IEmbeddingGenerator<string, Embedding<float>>`, computes cosine similarity scores, and filters matches using a configurable `minSimilarity` threshold.
- **Persistent Disk Index:** Saves chunks and vectors atomically to `data/vector-index.json` (temp file + overwrite move) and reloads them automatically on startup.
- **Grounded Q&A with Citations (`POST /api/ask`):** Injects retrieved chunks as context, enforces source-grounded responses, and returns citations with cosine similarity scores.
- **Unit Tests (`DocRagAPI.Tests`):** Automated `xUnit` test suite covering chunking, edge cases, cosine similarity, disk persistence, and similarity filtering without requiring a running Ollama instance.

## Prerequisites

- [.NET 11 SDK](https://dotnet.microsoft.com/)
- [Ollama](https://ollama.com/) running locally on `http://localhost:11434` with models pulled:
  ```bash
  ollama pull llama3.2:3b
  ollama pull nomic-embed-text