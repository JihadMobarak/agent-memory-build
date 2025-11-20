"""Embedding models for RAG pipeline."""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Wrapper for embedding models."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding model.

        Args:
            model_name: Model name
                - "all-MiniLM-L6-v2" (small, fast, 384 dim)
                - "all-mpnet-base-v2" (large, better quality, 768 dim)
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts to embeddings.

        Args:
            texts: List of text strings

        Returns:
            Numpy array of embeddings (n_texts, embedding_dim)
        """
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return np.array(embeddings)

    def get_dimension(self) -> int:
        """
        Return embedding dimension.

        Returns:
            Dimension of embeddings
        """
        return self.model.get_sentence_embedding_dimension()

    def encode_single(self, text: str) -> np.ndarray:
        """
        Encode a single text.

        Args:
            text: Text string

        Returns:
            Embedding vector
        """
        embedding = self.model.encode(text, show_progress_bar=False)
        return np.array(embedding)
