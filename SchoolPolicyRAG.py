import os
import re
import json
import uuid
from typing import List, Dict, Any, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
import dotenv
from dotenv import load_dotenv

def load_documents(docs_directory: str = "data/docs") -> List[Document]:
    """
    Load PDF documents from a directory
    
    Args:
        docs_directory: Path to directory containing PDF files
        
    Returns:
        List of loaded documents
    """
    print(f"Loading documents from: {docs_directory}")
    
    dir_loader = DirectoryLoader(
        docs_directory,
        glob="**/*.pdf",  # pattern to match PDF files
        loader_cls=PyMuPDFLoader,
        show_progress=False,
    )

    documents = dir_loader.load()
    
    # Add doc_id to metadata
    for doc in documents:
        src = doc.metadata.get('source', '')
        doc.metadata['doc_id'] = os.path.basename(src) if src else None
    
    print(f"Loaded {len(documents)} documents")
    return documents

def split_documents(documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 100) -> List[Document]:
    """
    Split documents into smaller chunks for better RAG performance
    
    Args:
        documents: List of documents to split
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of split document chunks
    """
    print("Cleaning and splitting documents...")
    
    # Clean text
    for d in documents:
        t = d.page_content
        t = re.sub(r'---\s*Page\s*\d+\s*of\s*\d+\s*---', ' ', t)  # remove page footers
        t = re.sub(r'\|\s*\n', '\n', t)                          # drop stray vertical bars
        t = re.sub(r'([A-Za-z])-\n([A-Za-z])', r'\1\2', t)       # de-hyphenate across EOL
        
        # Additional cleaning for better formatting:
        t = re.sub(r'\n\s+\n', '\n\n', t)                        # normalize paragraph breaks
        t = re.sub(r'([a-z])\n\s+([a-z])', r'\1 \2', t)          # join broken words
        t = re.sub(r'[ \t]+', ' ', t)                            # normalize spaces
        t = re.sub(r'\n{3,}', '\n\n', t)                         # max 2 consecutive newlines
        
        d.page_content = t.strip()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,  # Size of each chunk
        chunk_overlap=chunk_overlap,  # Overlap between chunks
        separators=[
            r'\n{2,}(?=\d{1,2}\.\s)',   # big break before lines like "12. Title"
            r'\n{2,}',                  # paragraph breaks
            r'\n',
            r' '
        ],
        is_separator_regex=True,
        length_function=len,
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(split_docs)} chunks")

    # Show example of a chunk
    if split_docs:
        print(f"\nExample chunk:")
        print(f"Content: {split_docs[0].page_content[:200]}...")
        print(f"Metadata: {split_docs[0].metadata}")

    return split_docs

class EmbeddingManager:
    """Handles document embedding generation using Sentence Transformers"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding model
        
        Args:
            model_name: HuggingFace model name for sentence embedding
        """
        self.model_name = model_name
        self.model = None
        self.load_model()

    def load_model(self):
        """Load the Sentence Transformer model"""
        try:
            print(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print(f"Model {self.model_name} loaded successfully. Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f"Failed to load {self.model_name} model: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts

        Args:
            texts: List of text strings to embed

        Returns:
            numpy array of embeddings with shape (len(texts), embedding_dim)
        """
        if not self.model:
            raise ValueError("Model not loaded.")
        
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Embeddings generated successfully with shape: {embeddings.shape}")
        return embeddings
        
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings generated by the model"""
        if not self.model:
            raise ValueError("Model not loaded.")
        return self.model.get_sentence_embedding_dimension()


class VectorStore:
    """Manages document embeddings in a chromadb vector store"""

    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "data/vector_store"):
        """
        Initialize the vector store

        Args:
            collection_name: Name of the ChromeDB collection
            persist_directory: Directory to save/persist the vector store
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self.initialize_store()

    def initialize_store(self):
        """Initialize chromadb client and collection"""
        try:
            # create persistent chromadb client
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            # get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "pdf document embeddings for RAG"}
            )
            print(f"Vector store initialised. Collection: {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        """
        Add documents and their embeddings to the vector store

        Args:
            documents: List of LangChain documents
            embeddings: Corresponding embeddings for the documents
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        print(f"Adding {len(documents)} documents to vector store...")

        # Prepare data for chromaDB
        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            # Generate unique ID
            doc_uid = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_uid)

            # Prepare metadata
            metadata = dict(doc.metadata)
            metadata['doc_id'] = metadata.get('doc_id')
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            # Document content
            documents_text.append(doc.page_content)

            # Embedding
            embeddings_list.append(embedding.tolist())

        # Add to collection
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text
            )
            print(f"Successfully added {len(documents)} documents to vector store")
            print(f"Total documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise


class RAGRetriever:
    """Handles query-based retrieval from the vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        """ 
        Initialize the retriever

        Args:
            vector_store: Vector store containing document embeddings
            embedding_manager: Manager for generating query embeddings
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query

        Args:
            query: the search query
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold

        Returns: 
            List of dictionaries containing retrieved documents and metadata
        """
        print(f"Retrieving documents for query: '{query}'")
        print(f"Top K: {top_k}, Score threshold: {score_threshold}")

        # Generate query embedding
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        # search in vector store
        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )

            # Process results
            retrieved_docs = []

            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]
                ids = results['ids'][0]

                for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
                    # convert distance to similarity score (chromaDB uses cosine distance)
                    similarity_score = 1.0 / (1.0 + distance)

                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            'id': doc_id,
                            'content': document,
                            'metadata': metadata,
                            'similarity_score': similarity_score,
                            'distance': distance,
                            'rank': i + 1
                        })
                print(f"Retrieved {len(retrieved_docs)} documents (after filtering)")
            
            else:
                print("No documents found")

            return retrieved_docs
        
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []

def rag(query: str, retriever: RAGRetriever, llm: ChatGroq, top_k: int = 5, 
        min_score: float = 0.1, question_id: str = "x") -> Dict[str, Any]:
    """
    Perform RAG (Retrieval-Augmented Generation) to answer a question
    
    Args:
        query: The question to answer
        retriever: RAGRetriever instance
        llm: Language model for generating answers
        top_k: Number of documents to retrieve
        min_score: Minimum similarity score threshold
        question_id: Unique identifier for the question
        
    Returns:
        Dictionary containing question, answer, and metadata
    """
    results = retriever.retrieve(query, top_k=top_k, score_threshold=min_score)
    if not results:
        return {"id": question_id, "question": query, "answers": "I don't know.", "doc_id": None}

    # Build context and choose best hit
    context = "\n\n".join([doc["content"] for doc in results])
    best = max(results, key=lambda d: d.get("similarity_score", 0.0))
    src = best["metadata"].get("doc_id") or best["metadata"].get("source_file") or best["metadata"].get("source") or ""
    doc_id = os.path.basename(src) if src else None

    # Ask model to generate answer
    prompt = (
        f"Based on the context, answer the question concisely. "
        f"If the specific information is not found in the context, respond with 'I don't know.'\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    )
    response = llm.invoke([prompt])
    answer_text = (getattr(response, "content", "") or "").strip()

    if not answer_text or answer_text.lower().startswith("i don't know"):
        return {"id": question_id, "question": query, "answers": "I don't know.", "doc_id": None}

    return {"id": question_id, "question": query, "answers": answer_text, "doc_id": doc_id}


def main():
    """Main execution function"""
    # Load environment variables
    load_dotenv()
    
    print("=== RAG Pipeline Initialization ===")

    # Load and process documents
    documents = load_documents()
    chunks = split_documents(documents)
    
    # Initialize components
    embedding_manager = EmbeddingManager()
    vectorstore = VectorStore()
    
    # Generate embeddings and store in vector database
    texts = [doc.page_content for doc in chunks]
    embeddings = embedding_manager.generate_embeddings(texts)
    vectorstore.add_documents(chunks, embeddings)

    # Initialize retriever
    rag_retriever = RAGRetriever(vectorstore, embedding_manager)
    
    # Initialize LLM
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("Warning: GROQ_API_KEY not found in environment variables")
        return
    
    groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    print(f"Using Groq model: {groq_model}")
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=groq_model,
        temperature=0.1,
        max_tokens=1024,
    )
    
    print("\n=== RAG Pipeline Ready ===")
    
    # Example queries
    queries = [
        ("q1", "What time do registers open?"),
        ("q2", "What are the four KS3 grading bands?"),
        ("q3", "How often is attendance reviewed?"),
        ("q4", "What is code of conduct?"),
        ("q5", "what is the purpose of the grading policy?"),
        ("q6", "Are assessment recorded?"),
        ("q7", "After how many unexcused absences will the school contact a guardian?")
    ]
    
    print("\n=== Running Example Queries ===")
    for qid, question in queries:
        print(f"\n--- Query {qid} ---")
        result = rag(question, rag_retriever, llm, question_id=qid)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()