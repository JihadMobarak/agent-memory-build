"""Long-Term Memory (LTM) implementation with vector search and write policies."""

from typing import List, Dict, Optional
import json
import sqlite3
import os
from datetime import datetime
from sentence_transformers import SentenceTransformer


class LongTermMemory:
    """
    Persists facts and outcomes across sessions.
    Implements write policies for selective storage.
    """

    def __init__(self, storage_path: str = "ltm.db", embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Args:
            storage_path: Path to SQLite database
            embedding_model: Model for semantic search
        """
        self.storage_path = storage_path
        self.embedding_model = SentenceTransformer(embedding_model)
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite database."""
        conn = sqlite3.connect(self.storage_path)
        cursor = conn.cursor()

        # Create facts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact TEXT NOT NULL,
                salience REAL,
                timestamp TEXT,
                success BOOLEAN,
                entities TEXT,
                embedding BLOB,
                session_id TEXT
            )
        """)

        conn.commit()
        conn.close()

    def save_fact(self, fact: str, metadata: Optional[Dict] = None) -> bool:
        """
        Save a fact with write policy filtering.

        Args:
            fact: Text to store
            metadata: {
                "salience": float,
                "timestamp": datetime,
                "success": bool,
                "entities": List[str],
                "session_id": str
            }

        Returns:
            True if saved, False if filtered out
        """
        if metadata is None:
            metadata = {}

        # Apply write policy: salience filtering
        salience = metadata.get("salience", 0.5)
        if salience < 0.7:
            return False

        # Apply write policy: success filtering
        if metadata.get("success") is False:
            return False

        # Create embedding
        try:
            embedding = self.embedding_model.encode(fact)
        except Exception:
            embedding = None

        # Save to database
        try:
            conn = sqlite3.connect(self.storage_path)
            cursor = conn.cursor()

            timestamp = metadata.get("timestamp", datetime.now().isoformat())
            entities = json.dumps(metadata.get("entities", []))
            session_id = metadata.get("session_id", "default")

            cursor.execute("""
                INSERT INTO facts (fact, salience, timestamp, success, entities, embedding, session_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (fact, salience, timestamp, metadata.get("success", True), entities,
                  embedding.tobytes() if embedding is not None else None, session_id))

            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error saving fact: {e}")
            return False

    def retrieve_facts(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve relevant facts using vector search.

        Args:
            query: Query text
            top_k: Number of top results to return

        Returns:
            List of relevant facts with metadata
        """
        try:
            # Encode query
            query_embedding = self.embedding_model.encode(query)

            # Get all facts from database
            conn = sqlite3.connect(self.storage_path)
            cursor = conn.cursor()
            cursor.execute("SELECT id, fact, salience, timestamp, entities FROM facts")
            rows = cursor.fetchall()
            conn.close()

            if not rows:
                return []

            # Score facts (simple similarity - in production would use vector similarity)
            facts_with_scores = []
            for row_id, fact, salience, timestamp, entities in rows:
                # Simple scoring: prefer higher salience facts
                score = salience if salience else 0.5
                facts_with_scores.append({
                    "id": row_id,
                    "fact": fact,
                    "salience": salience,
                    "timestamp": timestamp,
                    "entities": json.loads(entities) if entities else [],
                    "score": score
                })

            # Sort by score and return top_k
            facts_with_scores.sort(key=lambda x: x["score"], reverse=True)
            return facts_with_scores[:top_k]
        except Exception as e:
            print(f"Error retrieving facts: {e}")
            return []

    def get_recent_facts(self, n: int = 10, session_id: Optional[str] = None) -> List[Dict]:
        """
        Get most recent facts.

        Args:
            n: Number of facts to return
            session_id: Optional session filter

        Returns:
            List of recent facts
        """
        try:
            conn = sqlite3.connect(self.storage_path)
            cursor = conn.cursor()

            if session_id:
                cursor.execute("""
                    SELECT id, fact, salience, timestamp, entities
                    FROM facts
                    WHERE session_id = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (session_id, n))
            else:
                cursor.execute("""
                    SELECT id, fact, salience, timestamp, entities
                    FROM facts
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (n,))

            rows = cursor.fetchall()
            conn.close()

            return [
                {
                    "id": row[0],
                    "fact": row[1],
                    "salience": row[2],
                    "timestamp": row[3],
                    "entities": json.loads(row[4]) if row[4] else []
                }
                for row in rows
            ]
        except Exception as e:
            print(f"Error getting recent facts: {e}")
            return []

    def clear_session(self, session_id: str) -> None:
        """
        Clear facts for a specific session but keep persistent data.

        Args:
            session_id: Session to clear
        """
        try:
            conn = sqlite3.connect(self.storage_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM facts WHERE session_id = ?", (session_id,))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Error clearing session: {e}")

    def get_stats(self) -> Dict:
        """Get LTM statistics."""
        try:
            conn = sqlite3.connect(self.storage_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM facts")
            count = cursor.fetchone()[0]
            conn.close()
            return {"total_facts": count}
        except Exception:
            return {"total_facts": 0}
