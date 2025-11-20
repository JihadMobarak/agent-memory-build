# Agent Memory System

A sophisticated LLM agent with multi-layered memory systems, retrieval-augmented generation (RAG), and entity tracking capabilities. Demonstrates advanced memory architectures for stateful conversational AI.

## Features

- **Short-Term Memory (STM)**: Conversation context management with rolling buffer and LLM-based summarization
- **Long-Term Memory (LTM)**: Persistent fact storage with salience-based write policies and semantic search
- **Entity Memory**: Automatic entity and relationship extraction and tracking
- **RAG Pipeline**: Dual chunking strategies (fixed and recursive) with multiple embedding models
- **Comprehensive Testing**: Unit tests for all major components
- **Production Ready**: Config-driven design with extensive error handling

## Installation

### Requirements
- Python 3.10+
- Anthropic API key

### Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set API key
export ANTHROPIC_API_KEY="your-api-key-here"
```

## Quick Start

```python
from src.agent import MemoryAgent, load_config

# Load configuration
config = load_config("config.yaml")

# Initialize agent
agent = MemoryAgent(config)

# Ask a question
response = agent.answer("What is machine learning?")
print(response["answer"])
```

## Configuration

Customize behavior via `config.yaml`:

```yaml
corpus:
  path: "data/corpus"

chunking:
  strategy: "fixed"    # or "recursive"
  size: 512            # tokens
  overlap: 50          # tokens

embeddings:
  model: "all-MiniLM-L6-v2"  # or "all-mpnet-base-v2"

retrieval:
  top_k: 5
  vector_store_path: "./chroma_db"

memory:
  stm:
    enabled: true
    max_tokens: 2000
    strategy: "rolling"  # or "summarization"

  ltm:
    enabled: true
    storage_path: "ltm.db"
    write_policy:
      salience_threshold: 0.7

  entity:
    enabled: true
    storage_path: "entities.json"

agent:
  model: "claude-sonnet-4-20250514"
  max_tokens: 1500
  temperature: 0.0
```

## Architecture

### Components

#### Short-Term Memory (STM)
- Token-budgeted conversation history
- Rolling buffer or LLM-based summarization strategies
- Accurate token counting via tiktoken

#### Long-Term Memory (LTM)
- SQLite-based persistent storage
- Salience-based fact retention (threshold: 0.7)
- Vector-based semantic search
- Cross-session persistence

#### Entity Memory
- JSON-based entity storage
- Automatic entity extraction from responses
- Relationship tracking (entity-relation-entity)
- Context generation for improved answers

#### RAG Pipeline

**Chunking:**
- Fixed: Token-size based splitting with overlap
- Recursive: Hierarchical chunking respecting document structure

**Embeddings:**
- Small: all-MiniLM-L6-v2 (384D, fast)
- Large: all-mpnet-base-v2 (768D, quality)

**Retrieval:**
- ChromaDB vector database
- Semantic similarity search
- Metadata filtering support

#### Main Agent
- Orchestrates all components
- Multi-system context aggregation
- Claude API integration with token tracking
- Memory update policies after interactions

## Project Structure

```
agent-memory/
├── src/
│   ├── agent.py                 # Main agent orchestrator
│   ├── memory/
│   │   ├── short_term.py        # STM implementation
│   │   ├── long_term.py         # LTM implementation
│   │   └── entity.py            # Entity memory
│   ├── rag/
│   │   ├── chunkers.py          # Chunking strategies
│   │   ├── embeddings.py        # Embedding models
│   │   └── retriever.py         # ChromaDB retriever
│   └── utils/
│       ├── metrics.py           # Evaluation metrics
│       └── data_loader.py       # Data utilities
├── experiments/
│   ├── run_ablations.py         # Experiment runner
│   ├── configs/                 # Experiment configurations
│   └── results/                 # Outputs
├── tests/
│   ├── test_memory.py
│   ├── test_rag.py
│   └── test_agent.py
├── data/
│   ├── corpus/                  # Documents
│   ├── questions.json
│   └── gold_answers.json
├── config.yaml
├── requirements.txt
└── README.md
```

## Testing

Run the test suite:

```bash
# All tests
pytest tests/ -v

# Specific test file
pytest tests/test_memory.py -v

# With coverage
pytest tests/ --cov=src
```

## Running Ablation Studies

```bash
# All ablations
python experiments/run_ablations.py --experiment all

# Specific ablations
python experiments/run_ablations.py --experiment chunk_size
python experiments/run_ablations.py --experiment chunking_strategy
python experiments/run_ablations.py --experiment embeddings
python experiments/run_ablations.py --experiment memory_policy
```

## Key Design Decisions

1. **Token Budget Enforcement**: tiktoken for accurate token counting
2. **Salience-Based Storage**: Prevents LTM bloat while retaining important facts
3. **Recursive Chunking**: Preserves semantic coherence within chunks
4. **Deterministic Generation**: Temperature 0.0 for reproducible results
5. **Config-Driven Design**: Easy experimentation via YAML configuration

## Evaluation Metrics

- **Hit Rate @ 5**: Gold chunks in top-5 retrieved
- **Mean Reciprocal Rank (MRR)**: Ranking quality
- **Semantic Similarity**: Answer quality via embeddings
- **Latency**: Response time (p50, p95, mean)
- **Cost**: API cost estimation

## Performance

- Chunking: ~10-50ms per 1000 tokens
- Embedding: ~50-200ms per batch of 32
- Vector search: ~10-50ms for retrieval
- LLM generation: 1-5 seconds (dominant)

## Troubleshooting

**Import errors:**
```bash
pip install -r requirements.txt
```

**API authentication:**
```bash
export ANTHROPIC_API_KEY="your-key"
```

**No chunks retrieved:**
- Verify corpus files in `data/corpus/`
- Check chunking parameters in `config.yaml`

## Future Improvements

- Hybrid BM25+Dense retrieval
- Time-based TTL for LTM facts
- Answer source citations
- Knowledge graph integration
- Sensitive content filtering
- Multi-turn conversation optimization

## References

- [Anthropic Documentation](https://docs.anthropic.com/)
- [ChromaDB](https://www.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [RAG Best Practices](https://docs.anthropic.com/en/docs/build-a-system/agents)

---

**Status**: Production Ready | **License**: MIT
