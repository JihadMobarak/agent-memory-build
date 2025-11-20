"""Chunking strategies for RAG pipeline."""

from typing import List, Dict
import re
import tiktoken
import uuid


class BaseChunker:
    """Base class for chunkers."""

    def chunk(self, text: str, metadata: Dict) -> List[Dict]:
        """
        Chunk text into segments.

        Args:
            text: Text to chunk
            metadata: Metadata to attach

        Returns:
            List of chunks with metadata
        """
        raise NotImplementedError


class FixedChunker(BaseChunker):
    """
    Fixed-size chunks with overlap.
    Splits text into chunks of fixed token size.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        """
        Args:
            chunk_size: Size of each chunk in tokens
            overlap: Overlap between chunks in tokens
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = None

    def chunk(self, text: str, metadata: Dict) -> List[Dict]:
        """
        Split text into fixed-size chunks with overlap.

        Returns:
            List of dicts with text, chunk_id, and metadata
        """
        chunks = []
        tokens = self._tokenize(text)

        start_idx = 0
        chunk_num = 0

        while start_idx < len(tokens):
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start_idx:end_idx]
            chunk_text = self._detokenize(chunk_tokens)

            chunk_id = f"{metadata.get('source', 'doc')}_chunk_{chunk_num}"
            chunks.append({
                "text": chunk_text,
                "chunk_id": chunk_id,
                "metadata": {
                    **metadata,
                    "chunk_num": chunk_num,
                    "token_count": len(chunk_tokens)
                }
            })

            # Move forward with overlap
            start_idx = end_idx - self.overlap
            chunk_num += 1

        return chunks

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text."""
        if self.tokenizer:
            try:
                tokens = self.tokenizer.encode(text)
                return [str(t) for t in tokens]
            except Exception:
                pass
        # Fallback: split on whitespace
        return text.split()

    def _detokenize(self, tokens: List[str]) -> str:
        """Detokenize text."""
        if self.tokenizer:
            try:
                # If tokens are string representations of token ids
                token_ids = [int(t) for t in tokens if t.isdigit()]
                if token_ids:
                    return self.tokenizer.decode(token_ids)
            except Exception:
                pass
        # Fallback: join with spaces
        return " ".join(tokens)


class RecursiveChunker(BaseChunker):
    """
    Recursive character splitting that respects document structure.
    Tries to split on paragraphs, then sentences, then words.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        """
        Args:
            chunk_size: Size of each chunk in tokens
            overlap: Overlap between chunks in tokens
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = None

    def chunk(self, text: str, metadata: Dict) -> List[Dict]:
        """
        Recursively split text respecting structure.

        Splits on:
        1. Double newlines (paragraphs)
        2. Single newlines
        3. Sentences
        4. Characters (last resort)

        Returns:
            List of chunks with metadata
        """
        chunks = []
        chunk_num = 0

        # Start recursive splitting
        text_chunks = self._recursive_split(text)

        # Merge small chunks and create final chunks
        current_chunk = ""
        current_tokens = 0

        for text_part in text_chunks:
            part_tokens = self._count_tokens(text_part)

            # If adding this part would exceed chunk size
            if current_tokens + part_tokens > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_id = f"{metadata.get('source', 'doc')}_chunk_{chunk_num}"
                chunks.append({
                    "text": current_chunk.strip(),
                    "chunk_id": chunk_id,
                    "metadata": {
                        **metadata,
                        "chunk_num": chunk_num,
                        "token_count": current_tokens
                    }
                })
                # Start new chunk with overlap
                overlap_tokens = int(self.overlap)
                overlap_text = self._get_overlap_text(current_chunk, overlap_tokens)
                current_chunk = overlap_text + text_part
                current_tokens = self._count_tokens(current_chunk)
                chunk_num += 1
            else:
                current_chunk += text_part
                current_tokens += part_tokens

        # Add final chunk
        if current_chunk.strip():
            chunk_id = f"{metadata.get('source', 'doc')}_chunk_{chunk_num}"
            chunks.append({
                "text": current_chunk.strip(),
                "chunk_id": chunk_id,
                "metadata": {
                    **metadata,
                    "chunk_num": chunk_num,
                    "token_count": current_tokens
                }
            })

        return chunks

    def _recursive_split(self, text: str, depth: int = 0) -> List[str]:
        """
        Recursively split text on different delimiters.

        Args:
            text: Text to split
            depth: Current recursion depth

        Returns:
            List of text chunks
        """
        if depth == 0:
            # Try splitting on double newlines (paragraphs)
            delimiter = "\n\n"
        elif depth == 1:
            # Try splitting on single newlines
            delimiter = "\n"
        elif depth == 2:
            # Try splitting on sentences
            delimiter = r"(?<=[.!?])\s+"
        elif depth == 3:
            # Try splitting on spaces (words)
            delimiter = " "
        else:
            # Split on characters
            return list(text)

        parts = re.split(delimiter, text) if depth < 3 else text.split(delimiter)

        # Check if any part is too large
        too_large = False
        for part in parts:
            if self._count_tokens(part) > self.chunk_size:
                too_large = True
                break

        if too_large and depth < 4:
            # Recursively split large parts
            result = []
            for part in parts:
                if self._count_tokens(part) > self.chunk_size:
                    result.extend(self._recursive_split(part, depth + 1))
                else:
                    result.append(part)
            return result
        else:
            return parts

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                pass
        # Fallback
        return len(text.split())

    def _get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        """Get last N tokens of text for overlap."""
        if self.tokenizer:
            try:
                tokens = self.tokenizer.encode(text)
                overlap_token_ids = tokens[-overlap_tokens:] if overlap_tokens < len(tokens) else tokens
                return self.tokenizer.decode(overlap_token_ids)
            except Exception:
                pass
        # Fallback
        words = text.split()
        return " ".join(words[-overlap_tokens:]) if overlap_tokens < len(words) else text
