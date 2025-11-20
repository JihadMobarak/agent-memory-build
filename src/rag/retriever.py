"""RAG Retriever using ChromaDB."""

from typing import List, Dict, Optional
import os
import json
import chromadb
from .chunkers import BaseChunker
from .embeddings import EmbeddingModel


class RAGRetriever:
    """
    Complete RAG pipeline:
    - Ingest corpus
    - Create embeddings
    - Store in vector database
    - Retrieve relevant chunks
    """

    def __init__(
        self,
        chunker: BaseChunker,
        embedding_model: EmbeddingModel,
        vector_store_path: str = "./chroma_db"
    ):
        """
        Initialize RAG retriever.

        Args:
            chunker: Chunking strategy
            embedding_model: Embedding model
            vector_store_path: Path for ChromaDB
        """
        self.chunker = chunker
        self.embedding_model = embedding_model
        self.vector_store_path = vector_store_path

        # Initialize ChromaDB client with new API
        self.client = chromadb.PersistentClient(path=vector_store_path)
        self.collection = None
        self.metadata_store = {}  # Store metadata separately

    def ingest_corpus(self, corpus_path: str) -> None:
        """
        Load all documents from corpus_path.

        Args:
            corpus_path: Path to corpus directory
        """
        if not os.path.exists(corpus_path):
            print(f"Corpus path not found: {corpus_path}")
            return

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )

        # Process all files in corpus
        all_chunks = []
        all_embeddings = []
        all_ids = []
        all_metadatas = []

        for filename in os.listdir(corpus_path):
            if filename.startswith("."):
                continue

            file_path = os.path.join(corpus_path, filename)
            if not os.path.isfile(file_path):
                continue

            print(f"Processing {filename}...")

            # Load document
            try:
                content = self._load_document(file_path)
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                continue

            # Chunk document
            chunks = self.chunker.chunk(content, {"source": filename})

            # Create embeddings
            texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedding_model.encode(texts)

            # Add to lists
            for chunk, embedding in zip(chunks, embeddings):
                all_chunks.append(chunk["text"])
                all_embeddings.append(embedding.tolist())
                all_ids.append(chunk["chunk_id"])
                all_metadatas.append(chunk["metadata"])
                # Store full metadata separately
                self.metadata_store[chunk["chunk_id"]] = chunk["metadata"]

        # Add all to collection
        if all_chunks:
            self.collection.add(
                ids=all_ids,
                embeddings=all_embeddings,
                documents=all_chunks,
                metadatas=all_metadatas
            )
            print(f"Ingested {len(all_chunks)} chunks from corpus")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Retrieve relevant chunks.

        Args:
            query: Query text
            top_k: Number of results
            filters: Metadata filters (not fully supported by ChromaDB)

        Returns:
            List of relevant chunks with scores and metadata
        """
        if self.collection is None:
            print("No collection loaded. Ingest corpus first.")
            return []

        try:
            # Query collection
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k
            )

            # Format results
            retrieved_chunks = []
            if results["ids"] and len(results["ids"]) > 0:
                for chunk_id, text, distance in zip(
                    results["ids"][0],
                    results["documents"][0],
                    results["distances"][0]
                ):
                    # Convert distance to similarity (cosine distance to similarity)
                    similarity = 1 - distance  # For cosine distance

                    retrieved_chunks.append({
                        "text": text,
                        "score": similarity,
                        "chunk_id": chunk_id,
                        "metadata": self.metadata_store.get(chunk_id, {})
                    })

            return retrieved_chunks
        except Exception as e:
            print(f"Error retrieving chunks: {e}")
            return []

    def _load_document(self, file_path: str) -> str:
        """
        Load document from file.

        Supports txt, md, and basic pdf (txt extraction).

        Args:
            file_path: Path to file

        Returns:
            Document content as string
        """
        if file_path.endswith(".txt") or file_path.endswith(".md"):
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        elif file_path.endswith(".pdf"):
            try:
                import PyPDF2
                with open(file_path, "rb") as f:
                    reader = PyPDF2.PdfReader(f)
                    text = ""
                    for page in reader.pages:
                        text += page.extract_text()
                    return text
            except Exception as e:
                print(f"Error reading PDF: {e}")
                return ""
        elif file_path.endswith(".json"):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return json.dumps(data, indent=2)
                elif isinstance(data, list):
                    return "\n".join(str(item) for item in data)
                return str(data)
        else:
            # Try to read as text
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read()
            except Exception:
                return ""

    def clear(self) -> None:
        """Clear the collection."""
        if self.collection:
            self.client.delete_collection(name="documents")
            self.collection = None
            self.metadata_store = {}

    def get_stats(self) -> Dict:
        """Get retriever statistics."""
        if self.collection is None:
            return {"total_chunks": 0}

        try:
            count = self.collection.count()
            return {"total_chunks": count}
        except Exception:
            return {"total_chunks": len(self.metadata_store)}
