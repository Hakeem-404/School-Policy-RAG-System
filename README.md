# School-Policy-RAG-System

A Retrieval-Augmented Generation (RAG) system for answering questions about school policy documents using PDF processing, semantic search, and language model generation.

## Features

- PDF document processing and text extraction
- Semantic chunking with context preservation
- Local embedding generation using SentenceTransformers
- Vector storage with ChromaDB
- Query processing with similarity-based retrieval
- LLM-powered answer generation with source attribution
- Reliable "I don't know" responses for unanswerable questions

## Requirements

- Python 3.8+
- PDF documents (provided in `data/docs/` directory)
- Groq API key for LLM inference

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
school_policy_rag/
├── main.py                 # Main RAG implementation
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── .env                   # Environment variables (create this)
├── data/
│   ├── docs/              # PDF policy documents
│   │   ├── attendance_policy.pdf
│   │   ├── grading_policy.pdf
│   │   └── code_of_conduct.pdf
│   └── vector_store/      # ChromaDB storage (auto-created)
    └──  notebook/
      └── SchoolPolicyRAG.ipynb  # Jypiter notebook version of the Main RAG implementation
```

## Usage

### Basic Usage
```
Run either the notebook or the SchoolPolicyRAG.py file

```

## Configuration

### Key Parameters

- **Chunk Size**: 1000 characters (adjustable in `split_documents()`)
- **Chunk Overlap**: 100 characters
- **Similarity Threshold**: 0.1 (adjustable in `rag()` function)
- **Top-K Retrieval**: 5 documents (adjustable in `rag()` function)
- **LLM Temperature**: 0.1 for factual responses

### Customization

To modify system behavior:

1. **Change embedding model**: Update `model_name` in `EmbeddingManager`
2. **Adjust chunking**: Modify `chunk_size` and `chunk_overlap` parameters
3. **Update retrieval settings**: Change `top_k` and `min_score` in `rag()` function
4. **Switch LLM**: Replace Groq API with different provider in `main()`

## Output Format

The system returns JSON responses in this format:

```json
{
  "id": "q1",
  "question": "What time do registers open?",
  "answers": "Registers open at 08:40",
  "doc_id": "attendance_policy.pdf"
}
```

For unanswerable questions:
```json
{
  "id": "q2",
  "question": "What is the school's phone number?",
  "answers": "I don't know.",
  "doc_id": null
}
```

## Dependencies

- `langchain-core`: Document processing and text splitting
- `langchain-community`: PDF document loaders
- `sentence-transformers`: Local embedding generation
- `chromadb`: Vector database storage
- `langchain-groq`: LLM API integration
- `numpy`: Numerical operations
- `python-dotenv`: Environment variable management

## Troubleshooting

**Missing API Key**: Ensure your `.env` file contains a valid `GROQ_API_KEY`

**Import Errors**: Install all dependencies with `pip install -r requirements.txt`

**No Documents Found**: Verify PDF files exist in `data/docs/` directory

**Vector Store Issues**: Delete `data/vector_store/` directory to reset the database

**Memory Issues**: Reduce batch size in embedding generation for large document sets
