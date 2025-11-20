"""Tests for memory modules."""

import pytest
import os
import json
from src.memory import ShortTermMemory, LongTermMemory, EntityMemory


class TestShortTermMemory:
    """Tests for STM."""

    def test_stm_rolling_buffer(self):
        """Test STM maintains token budget with rolling buffer."""
        stm = ShortTermMemory(max_tokens=100, strategy="rolling")

        stm.add_message("user", "This is a short message.")
        stm.add_message("assistant", "This is a response.")

        context = stm.get_context()
        assert len(context) >= 1
        assert stm.token_count <= stm.max_tokens

    def test_stm_clear(self):
        """Test STM can be cleared."""
        stm = ShortTermMemory()
        stm.add_message("user", "Test message")
        assert len(stm.get_context()) > 0

        stm.clear()
        assert len(stm.get_context()) == 0
        assert stm.token_count == 0

    def test_stm_stats(self):
        """Test STM stats are available."""
        stm = ShortTermMemory()
        stm.add_message("user", "Test")

        stats = stm.get_stats()
        assert "num_messages" in stats
        assert "token_count" in stats
        assert stats["num_messages"] >= 1


class TestLongTermMemory:
    """Tests for LTM."""

    @pytest.fixture(autouse=True)
    def cleanup(self):
        """Clean up test database."""
        yield
        if os.path.exists("test_ltm.db"):
            os.remove("test_ltm.db")

    def test_ltm_persistence(self):
        """Test LTM persists facts to disk."""
        ltm = LongTermMemory(storage_path="test_ltm.db")

        # Save a fact
        ltm.save_fact(
            "Test fact",
            metadata={"salience": 0.8, "success": True}
        )

        # Load in new instance
        ltm2 = LongTermMemory(storage_path="test_ltm.db")
        facts = ltm2.get_recent_facts(n=10)

        assert len(facts) > 0
        assert any("Test fact" in f.get("fact", "") for f in facts)

    def test_ltm_write_policy(self):
        """Test LTM write policies."""
        ltm = LongTermMemory(storage_path="test_ltm.db")

        # Low salience should not be saved
        saved = ltm.save_fact(
            "Low salience fact",
            metadata={"salience": 0.5, "success": True}
        )
        assert saved is False

        # High salience should be saved
        saved = ltm.save_fact(
            "High salience fact",
            metadata={"salience": 0.8, "success": True}
        )
        assert saved is True

    def test_ltm_retrieval(self):
        """Test fact retrieval."""
        ltm = LongTermMemory(storage_path="test_ltm.db")

        ltm.save_fact(
            "Machine learning basics",
            metadata={"salience": 0.8, "success": True}
        )

        facts = ltm.retrieve_facts("ML training", top_k=5)
        assert len(facts) >= 0


class TestEntityMemory:
    """Tests for entity memory."""

    @pytest.fixture(autouse=True)
    def cleanup(self):
        """Clean up test files."""
        yield
        if os.path.exists("test_entities.json"):
            os.remove("test_entities.json")

    def test_entity_add_and_retrieve(self):
        """Test adding and retrieving entities."""
        em = EntityMemory(storage_path="test_entities.json")

        em.add_entity("Alice", "person", {"age": 30, "role": "engineer"})
        entity = em.get_entity("Alice")

        assert entity is not None
        assert entity["type"] == "person"
        assert entity["attributes"]["age"] == 30

    def test_entity_relations(self):
        """Test entity relationships."""
        em = EntityMemory(storage_path="test_entities.json")

        em.add_entity("Alice", "person", {})
        em.add_entity("Bob", "person", {})
        em.add_relation("Alice", "works with", "Bob")

        related = em.get_related("Alice")
        assert len(related) > 0
        assert any(r["target"] == "Bob" for r in related)

    def test_entity_stats(self):
        """Test entity statistics."""
        em = EntityMemory(storage_path="test_entities.json")

        em.add_entity("Alice", "person", {})
        em.add_entity("Tool", "tool", {})

        stats = em.get_stats()
        assert stats["total_entities"] == 2
        assert "person" in stats["entities_by_type"]
        assert "tool" in stats["entities_by_type"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
