"""Tests for agent integration."""

import pytest
import os
import tempfile
import yaml
from src.agent import MemoryAgent, load_config
from src.utils.data_loader import prepare_corpus, create_sample_questions_and_answers


class TestMemoryAgent:
    """Tests for memory agent."""

    @pytest.fixture
    def agent_setup(self):
        """Set up agent with test config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Prepare corpus
            corpus_path = os.path.join(tmpdir, "corpus")
            os.makedirs(corpus_path)

            with open(os.path.join(corpus_path, "doc1.txt"), "w") as f:
                f.write("Python is a programming language. " * 10)

            with open(os.path.join(corpus_path, "doc2.txt"), "w") as f:
                f.write("Machine learning algorithms learn from data. " * 10)

            # Create config
            config = {
                "corpus": {"path": corpus_path},
                "chunking": {"strategy": "fixed", "size": 256, "overlap": 25},
                "embeddings": {"model": "all-MiniLM-L6-v2"},
                "retrieval": {"top_k": 5, "vector_store_path": os.path.join(tmpdir, "chroma_db")},
                "memory": {
                    "stm": {"enabled": True, "max_tokens": 2000, "strategy": "rolling"},
                    "ltm": {"enabled": True, "storage_path": os.path.join(tmpdir, "ltm.db")},
                    "entity": {"enabled": True, "storage_path": os.path.join(tmpdir, "entities.json")}
                },
                "agent": {
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": 500,
                    "temperature": 0.0
                }
            }

            agent = MemoryAgent(config)
            yield agent, tmpdir

    def test_agent_initialization(self, agent_setup):
        """Test agent initializes correctly."""
        agent, _ = agent_setup

        assert agent.stm is not None
        assert agent.ltm is not None
        assert agent.entity_memory is not None
        assert agent.retriever is not None

    def test_agent_stats(self, agent_setup):
        """Test agent statistics."""
        agent, _ = agent_setup

        stats = agent.get_stats()

        assert "stm" in stats
        assert "ltm" in stats
        assert "entity_memory" in stats
        assert "retriever" in stats

    def test_agent_reset_session(self, agent_setup):
        """Test session reset."""
        agent, _ = agent_setup

        if agent.stm:
            agent.stm.add_message("user", "Test message")
            assert len(agent.stm.get_context()) > 0

            agent.reset_session()
            assert len(agent.stm.get_context()) == 0


class TestConfigLoading:
    """Tests for configuration loading."""

    def test_load_config(self):
        """Test loading configuration."""
        # Create temp config
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({
                "corpus": {"path": "data/corpus"},
                "chunking": {"strategy": "fixed", "size": 512},
            }, f)
            config_file = f.name

        try:
            config = load_config(config_file)
            assert "corpus" in config
            assert "chunking" in config
        finally:
            os.unlink(config_file)

    def test_load_nonexistent_config(self):
        """Test handling of missing config."""
        config = load_config("nonexistent_config.yaml")
        assert config == {}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
