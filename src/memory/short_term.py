"""Short-Term Memory (STM) implementation with rolling buffer and summarization strategies."""

from typing import List, Dict
import tiktoken
from anthropic import Anthropic


class ShortTermMemory:
    """
    Maintains working memory within a session.
    Supports rolling buffer or summarization buffer.
    """

    def __init__(self, max_tokens: int = 2000, strategy: str = "rolling", model: str = "claude-sonnet-4-20250514"):
        """
        Args:
            max_tokens: Maximum token budget
            strategy: "rolling" or "summarization"
            model: Claude model to use for summarization
        """
        self.max_tokens = max_tokens
        self.strategy = strategy
        self.model = model
        self.messages: List[Dict] = []
        self.token_count = 0
        self.summarization_count = 0

        # Initialize tokenizer
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # Fallback tokenizer
            self.tokenizer = None

        # Initialize Anthropic client
        self.client = Anthropic()

    def add_message(self, role: str, content: str) -> None:
        """
        Add a message to short-term memory.

        Args:
            role: "user" or "assistant"
            content: Message content
        """
        message = {"role": role, "content": content}
        token_count = self._count_tokens(content)

        # Add message
        self.messages.append(message)
        self.token_count += token_count

        # Enforce token budget
        self._truncate_to_budget()

    def get_context(self) -> List[Dict]:
        """
        Get context within token budget.

        Returns:
            List of messages that fit within token budget
        """
        return self.messages.copy()

    def clear(self) -> None:
        """Clear all messages."""
        self.messages = []
        self.token_count = 0
        self.summarization_count = 0

    def _count_tokens(self, text: str) -> int:
        """
        Count tokens using tiktoken.

        Args:
            text: Text to count tokens for

        Returns:
            Number of tokens
        """
        if self.tokenizer is None:
            # Rough fallback: ~4 chars per token
            return len(text) // 4
        try:
            return len(self.tokenizer.encode(text))
        except Exception:
            return len(text) // 4

    def _truncate_to_budget(self) -> None:
        """Ensure messages fit within token budget."""
        if self.strategy == "rolling":
            self._rolling_buffer_truncate()
        elif self.strategy == "summarization":
            self._summarization_buffer_truncate()
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _rolling_buffer_truncate(self) -> None:
        """
        Implement rolling buffer strategy.
        Keep recent messages while removing oldest when over budget.
        """
        while self.token_count > self.max_tokens and len(self.messages) > 1:
            removed_message = self.messages.pop(0)
            removed_tokens = self._count_tokens(removed_message["content"])
            self.token_count -= removed_tokens

    def _summarization_buffer_truncate(self) -> None:
        """
        Implement summarization buffer strategy.
        Compress old messages using LLM when over budget.
        """
        if self.token_count <= self.max_tokens:
            return

        # Only summarize if we have more than 2 messages and haven't summarized too many times
        if len(self.messages) <= 2 or self.summarization_count >= 3:
            # Fallback to rolling buffer
            self._rolling_buffer_truncate()
            return

        try:
            # Summarize oldest half of conversation
            split_point = max(1, len(self.messages) // 2)
            messages_to_summarize = self.messages[:split_point]
            messages_to_keep = self.messages[split_point:]

            # Create summary using Claude
            conversation_text = "\n".join(
                [f"{msg['role'].upper()}: {msg['content']}" for msg in messages_to_summarize]
            )

            response = self.client.messages.create(
                model=self.model,
                max_tokens=500,
                messages=[
                    {
                        "role": "user",
                        "content": f"Summarize the following conversation in 2-3 sentences, preserving key facts:\n\n{conversation_text}"
                    }
                ]
            )

            summary = response.content[0].text

            # Replace old messages with summary
            summary_message = {"role": "user", "content": f"[SUMMARY] {summary}"}
            old_tokens = sum(self._count_tokens(msg["content"]) for msg in messages_to_summarize)
            new_tokens = self._count_tokens(summary_message["content"])

            self.messages = [summary_message] + messages_to_keep
            self.token_count = new_tokens + sum(
                self._count_tokens(msg["content"]) for msg in messages_to_keep
            )
            self.summarization_count += 1

            # If still over budget, apply rolling buffer
            if self.token_count > self.max_tokens:
                self._rolling_buffer_truncate()
        except Exception as e:
            # If summarization fails, fallback to rolling buffer
            print(f"Summarization failed ({e}), using rolling buffer")
            self._rolling_buffer_truncate()

    def get_stats(self) -> Dict:
        """Get current memory statistics."""
        return {
            "num_messages": len(self.messages),
            "token_count": self.token_count,
            "max_tokens": self.max_tokens,
            "utilization": self.token_count / self.max_tokens,
            "summarization_count": self.summarization_count,
        }
