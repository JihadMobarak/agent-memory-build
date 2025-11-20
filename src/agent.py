"""Main agent class orchestrating all components."""

import time
from typing import List, Dict, Optional
import yaml
from anthropic import Anthropic
from .memory import ShortTermMemory, LongTermMemory, EntityMemory
from .rag.retriever import RAGRetriever
from .rag.chunkers import FixedChunker, RecursiveChunker
from .rag.embeddings import EmbeddingModel


class MemoryAgent:
    """
    Main agent orchestrating all components:
    - Short-term memory
    - Long-term memory
    - Entity memory
    - RAG retrieval
    - LLM generation
    """

    def __init__(self, config: Dict):
        """
        Initialize agent based on config.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.client = Anthropic()

        # Initialize memory components
        stm_config = config.get("memory", {}).get("stm", {})
        if stm_config.get("enabled", True):
            self.stm = ShortTermMemory(
                max_tokens=stm_config.get("max_tokens", 2000),
                strategy=stm_config.get("strategy", "rolling"),
                model=config.get("agent", {}).get("model", "claude-sonnet-4-20250514")
            )
        else:
            self.stm = None

        ltm_config = config.get("memory", {}).get("ltm", {})
        if ltm_config.get("enabled", True):
            self.ltm = LongTermMemory(
                storage_path=ltm_config.get("storage_path", "ltm.db"),
                embedding_model=config.get("embeddings", {}).get("model", "all-MiniLM-L6-v2")
            )
        else:
            self.ltm = None

        entity_config = config.get("memory", {}).get("entity", {})
        if entity_config.get("enabled", True):
            self.entity_memory = EntityMemory(
                storage_path=entity_config.get("storage_path", "entities.json"),
                model=config.get("agent", {}).get("model", "claude-sonnet-4-20250514")
            )
        else:
            self.entity_memory = None

        # Initialize RAG components
        chunking_config = config.get("chunking", {})
        if chunking_config.get("strategy", "fixed") == "fixed":
            chunker = FixedChunker(
                chunk_size=chunking_config.get("size", 512),
                overlap=chunking_config.get("overlap", 50)
            )
        else:
            chunker = RecursiveChunker(
                chunk_size=chunking_config.get("size", 512),
                overlap=chunking_config.get("overlap", 50)
            )

        embedding_config = config.get("embeddings", {})
        embedding_model = EmbeddingModel(model_name=embedding_config.get("model", "all-MiniLM-L6-v2"))

        retrieval_config = config.get("retrieval", {})
        self.retriever = RAGRetriever(
            chunker=chunker,
            embedding_model=embedding_model,
            vector_store_path=retrieval_config.get("vector_store_path", "./chroma_db")
        )

        # Initialize corpus
        corpus_path = config.get("corpus", {}).get("path", "data/corpus")
        self.retriever.ingest_corpus(corpus_path)

        self.session_id = None

    def answer(self, question: str, session_id: Optional[str] = None) -> Dict:
        """
        Answer a question using all memory systems.

        Args:
            question: Question to answer
            session_id: Optional session identifier

        Returns:
            Dictionary with answer and metadata
        """
        if session_id:
            self.session_id = session_id
        else:
            self.session_id = f"session_{int(time.time())}"

        start_time = time.time()

        # 1. Retrieve context from RAG
        retrieval_config = self.config.get("retrieval", {})
        top_k = retrieval_config.get("top_k", 5)
        retrieved_chunks = self.retriever.retrieve(question, top_k=top_k)

        # 2. Load relevant facts from LTM
        ltm_facts = []
        if self.ltm:
            ltm_facts = self.ltm.retrieve_facts(question, top_k=3)

        # 3. Get STM context
        stm_context = []
        if self.stm:
            stm_context = self.stm.get_context()

        # 4. Get relevant entity information
        entity_context = ""
        entities_used = []
        if self.entity_memory:
            # Extract entities from question
            extracted = self.entity_memory.extract_entities(question)
            for entity in extracted:
                entity_name = entity.get("name")
                if entity_name:
                    entities_used.append(entity_name)
                    entity_info = self.entity_memory.get_entity(entity_name)
                    if entity_info:
                        related = self.entity_memory.get_related(entity_name)
                        for rel in related:
                            self.entity_memory.add_relation(entity_name, rel["relation"], rel["target"])

            entity_context = self.entity_memory.get_entity_context(entities_used)

        # 5. Construct prompt
        prompt = self._construct_prompt(
            question=question,
            rag_context=retrieved_chunks,
            ltm_facts=ltm_facts,
            stm_context=stm_context,
            entities=entity_context
        )

        # 6. Call Claude API
        response_data = self._call_claude(prompt)
        answer = response_data.get("answer", "")
        tokens_used = response_data.get("tokens", {})

        # 7. Extract entities from response
        if self.entity_memory:
            response_entities = self.entity_memory.extract_entities(answer)

        # 8. Update memories
        self._update_memories(
            question=question,
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            tokens_used=tokens_used
        )

        latency = time.time() - start_time

        return {
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
            "entities_used": entities_used,
            "tokens_used": tokens_used,
            "latency": latency,
            "stm_context_length": len(stm_context),
            "ltm_facts_count": len(ltm_facts)
        }

    def _construct_prompt(
        self,
        question: str,
        rag_context: List[Dict],
        ltm_facts: List[Dict],
        stm_context: List[Dict],
        entities: str
    ) -> str:
        """Build the complete prompt."""
        prompt_parts = []

        # System instruction
        prompt_parts.append("You are a helpful assistant with access to the following context.")

        # RAG context
        if rag_context:
            prompt_parts.append("\n## Retrieved Documents:")
            for i, chunk in enumerate(rag_context, 1):
                score = chunk.get("score", 0)
                text = chunk.get("text", "")[:200]  # Truncate for brevity
                prompt_parts.append(f"{i}. (score: {score:.3f}) {text}...")

        # LTM facts
        if ltm_facts:
            prompt_parts.append("\n## Relevant Facts from Memory:")
            for fact in ltm_facts:
                prompt_parts.append(f"- {fact.get('fact', '')}")

        # Entity context
        if entities:
            prompt_parts.append(f"\n## Known Entities:\n{entities}")

        # STM context
        if stm_context:
            prompt_parts.append("\n## Conversation History:")
            for msg in stm_context[-3:]:  # Last 3 messages
                role = msg.get("role", "user").upper()
                content = msg.get("content", "")[:100]
                prompt_parts.append(f"{role}: {content}...")

        prompt_parts.append(f"\nQuestion: {question}")
        prompt_parts.append("Please answer the question based on the provided context.")

        return "\n".join(prompt_parts)

    def _call_claude(self, prompt: str) -> Dict:
        """
        Call Claude API and track metrics.

        Args:
            prompt: Prompt to send to Claude

        Returns:
            Dictionary with answer and token counts
        """
        try:
            agent_config = self.config.get("agent", {})
            response = self.client.messages.create(
                model=agent_config.get("model", "claude-sonnet-4-20250514"),
                max_tokens=agent_config.get("max_tokens", 1500),
                temperature=agent_config.get("temperature", 0.0),
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            answer = response.content[0].text if response.content else ""

            return {
                "answer": answer,
                "tokens": {
                    "input": response.usage.input_tokens,
                    "output": response.usage.output_tokens
                }
            }
        except Exception as e:
            print(f"Error calling Claude: {e}")
            return {
                "answer": f"Error: {str(e)}",
                "tokens": {"input": 0, "output": 0}
            }

    def _update_memories(
        self,
        question: str,
        answer: str,
        retrieved_chunks: List[Dict],
        tokens_used: Dict
    ) -> None:
        """Update STM, LTM, and Entity Memory."""
        # Add to STM
        if self.stm:
            self.stm.add_message("user", question)
            self.stm.add_message("assistant", answer)

        # Save to LTM (with salience scoring)
        if self.ltm:
            # Simple salience: higher if we retrieved relevant chunks
            num_chunks = len(retrieved_chunks)
            salience = min(0.5 + (num_chunks * 0.1), 1.0)

            ltm_fact = f"Q: {question[:100]}... A: {answer[:100]}..."
            self.ltm.save_fact(
                ltm_fact,
                metadata={
                    "salience": salience,
                    "success": True,
                    "session_id": self.session_id,
                    "entities": []
                }
            )

        # Extract and store entities from answer
        if self.entity_memory:
            extracted = self.entity_memory.extract_entities(answer)

    def reset_session(self) -> None:
        """Clear STM but keep LTM and entities."""
        if self.stm:
            self.stm.clear()
        self.session_id = None

    def get_stats(self) -> Dict:
        """Get system statistics."""
        stats = {}

        if self.stm:
            stats["stm"] = self.stm.get_stats()

        if self.ltm:
            stats["ltm"] = self.ltm.get_stats()

        if self.entity_memory:
            stats["entity_memory"] = self.entity_memory.get_stats()

        stats["retriever"] = self.retriever.get_stats()

        return stats


def load_config(config_path: str = "config.yaml") -> Dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Config file not found: {config_path}")
        return {}
    except Exception as e:
        print(f"Error loading config: {e}")
        return {}
