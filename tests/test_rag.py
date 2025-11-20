"""Tests for RAG pipeline."""

import pytest
import os
import tempfile
from src.rag.chunkers import FixedChunker, RecursiveChunker
from src.rag.embeddings import EmbeddingModel
from src.rag.retriever import RAGRetriever


class TestFixedChunker:
    """Tests for FixedChunker."""

    def test_fixed_chunker_creates_chunks(self):
        """Test fixed chunker produces chunks."""
        chunker = FixedChunker(chunk_size=100, overlap=10)

        text = "This is a sample document. " * 20
        chunks = chunker.chunk(text, {"source": "test"})

        assert len(chunks) > 0
        assert all("text" in c for c in chunks)
        assert all("chunk_id" in c for c in chunks)
        assert all("metadata" in c for c in chunks)

    def test_fixed_chunker_metadata(self):
        """Test chunk metadata."""
        chunker = FixedChunker(chunk_size=100, overlap=10)

        text = "Test " * 50
        chunks = chunker.chunk(text, {"source": "doc1.txt"})

        assert chunks[0]["metadata"]["source"] == "doc1.txt"
        assert "chunk_num" in chunks[0]["metadata"]
        assert "token_count" in chunks[0]["metadata"]


class TestRecursiveChunker:
    """Tests for RecursiveChunker."""

    def test_recursive_chunker_creates_chunks(self):
        """Test recursive chunker produces chunks."""
        chunker = RecursiveChunker(chunk_size=100, overlap=10)

        text = """First paragraph.

Second paragraph with some text.

Third paragraph here."""

        chunks = chunker.chunk(text, {"source": "test"})

        assert len(chunks) > 0
        assert all("text" in c for c in chunks)

    def test_recursive_respects_structure(self):
        """Test recursive chunker respects document structure."""
        chunker = RecursiveChunker(chunk_size=200, overlap=20)

        text = """Paragraph 1 line 1
Paragraph 1 line 2

Paragraph 2 line 1
Paragraph 2 line 2"""

        chunks = chunker.chunk(text, {"source": "test"})

        # Chunks should be created
        assert len(chunks) > 0


class TestEmbeddingModel:
    """Tests for embedding models."""

    def test_embedding_model_small(self):
        """Test small embedding model."""
        model = EmbeddingModel(model_name="all-MiniLM-L6-v2")

        embeddings = model.encode(["Hello world", "This is a test"])

        assert embeddings.shape[0] == 2
        assert embeddings.shape[1] == 384  # MiniLM dimension

    def test_embedding_dimensions(self):
        """Test embedding dimensions."""
        model = EmbeddingModel(model_name="all-MiniLM-L6-v2")

        dim = model.get_dimension()
        assert dim == 384

    def test_single_embedding(self):
        """Test single text embedding."""
        model = EmbeddingModel(model_name="all-MiniLM-L6-v2")

        embedding = model.encode_single("Test text")

        assert embedding.shape[0] == 384


class TestRAGRetriever:
    """Tests for RAG retriever."""

    @pytest.fixture
    def setup_retriever(self):
        """Set up retriever with test corpus."""
        chunker = FixedChunker(chunk_size=100, overlap=10)
        embedding_model = EmbeddingModel("all-MiniLM-L6-v2")

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test corpus
            corpus_path = os.path.join(tmpdir, "corpus")
            os.makedirs(corpus_path)

            with open(os.path.join(corpus_path, "doc1.txt"), "w") as f:
                f.write("Machine learning is a field of artificial intelligence. " * 5)

            with open(os.path.join(corpus_path, "doc2.txt"), "w") as f:
                f.write("Deep learning uses neural networks. " * 5)

            # Create retriever
            db_path = os.path.join(tmpdir, "chroma_db")
            retriever = RAGRetriever(chunker, embedding_model, db_path)

            # Ingest corpus
            retriever.ingest_corpus(corpus_path)

            yield retriever, corpus_path

    def test_retriever_ingests_corpus(self, setup_retriever):
        """Test retriever can ingest corpus."""
        retriever, _ = setup_retriever

        stats = retriever.get_stats()
        assert stats["total_chunks"] > 0

    def test_retriever_retrieves_chunks(self, setup_retriever):
        """Test retriever returns relevant chunks."""
        retriever, _ = setup_retriever

        results = retriever.retrieve("machine learning", top_k=3)

        assert len(results) > 0
        assert all("text" in r for r in results)
        assert all("score" in r for r in results)
        assert all("chunk_id" in r for r in results)

    def test_retriever_respects_top_k(self, setup_retriever):
        """Test retriever respects top_k parameter."""
        retriever, _ = setup_retriever

        results = retriever.retrieve("neural networks", top_k=2)

        assert len(results) <= 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
