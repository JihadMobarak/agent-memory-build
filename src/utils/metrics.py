"""Evaluation metrics for RAG and agent performance."""

from typing import List, Dict
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


def hit_rate_at_k(retrieved_chunks: List[str], gold_chunks: List[str], k: int = 5) -> float:
    """
    Hit rate: Did any gold chunk appear in top-k?

    Args:
        retrieved_chunks: List of retrieved chunk IDs
        gold_chunks: List of gold chunk IDs
        k: Cutoff rank

    Returns:
        1.0 if hit, 0.0 if miss
    """
    top_k_chunks = set(retrieved_chunks[:k])
    gold_chunks_set = set(gold_chunks)
    return 1.0 if len(top_k_chunks & gold_chunks_set) > 0 else 0.0


def mean_reciprocal_rank(retrieved_chunks: List[str], gold_chunks: List[str]) -> float:
    """
    Mean Reciprocal Rank (MRR): 1/rank of first gold chunk.

    Args:
        retrieved_chunks: List of retrieved chunk IDs
        gold_chunks: List of gold chunk IDs

    Returns:
        MRR score (0.0 if no gold chunk found)
    """
    gold_chunks_set = set(gold_chunks)
    for rank, chunk_id in enumerate(retrieved_chunks, 1):
        if chunk_id in gold_chunks_set:
            return 1.0 / rank
    return 0.0


def semantic_similarity(answer: str, reference: str, model_name: str = "all-MiniLM-L6-v2") -> float:
    """
    Semantic similarity between answer and reference using embeddings.

    Args:
        answer: Generated answer
        reference: Reference/gold answer
        model_name: Embedding model to use

    Returns:
        Cosine similarity score [0, 1]
    """
    try:
        model = SentenceTransformer(model_name)
        embeddings = model.encode([answer, reference])
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return float(similarity)
    except Exception as e:
        print(f"Error computing semantic similarity: {e}")
        return 0.0


def calculate_latency_stats(latencies: List[float]) -> Dict:
    """
    Calculate latency statistics.

    Args:
        latencies: List of latency values in seconds

    Returns:
        Dictionary with p50, p95, mean, std
    """
    if not latencies:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "std": 0.0}

    latencies_sorted = sorted(latencies)
    return {
        "p50": float(np.percentile(latencies_sorted, 50)),
        "p95": float(np.percentile(latencies_sorted, 95)),
        "mean": float(np.mean(latencies_sorted)),
        "std": float(np.std(latencies_sorted))
    }


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    """
    Estimate cost for Claude API.

    Uses current pricing:
    - Input: $3 per million tokens
    - Output: $15 per million tokens

    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens

    Returns:
        Estimated cost in dollars
    """
    input_cost = (input_tokens / 1_000_000) * 3.0
    output_cost = (output_tokens / 1_000_000) * 15.0
    return input_cost + output_cost


class MetricsAggregator:
    """Aggregate metrics across multiple questions."""

    def __init__(self):
        """Initialize metrics aggregator."""
        self.results: Dict[str, Dict] = {}

    def add_result(self, question_id: str, metrics: Dict) -> None:
        """
        Add result for a question.

        Args:
            question_id: Question ID
            metrics: Dictionary of metric values
        """
        self.results[question_id] = metrics

    def get_summary(self) -> Dict:
        """
        Get aggregate summary statistics.

        Returns:
            Dictionary with mean and std for all metrics
        """
        if not self.results:
            return {}

        # Get all metric names from first result
        first_result = next(iter(self.results.values()))
        metric_names = list(first_result.keys())

        summary = {}
        for metric_name in metric_names:
            values = []
            for result in self.results.values():
                if metric_name in result and isinstance(result[metric_name], (int, float)):
                    values.append(result[metric_name])

            if values:
                summary[f"{metric_name}_mean"] = float(np.mean(values))
                summary[f"{metric_name}_std"] = float(np.std(values))

        return summary

    def save_results(self, output_path: str) -> None:
        """
        Save results to JSON file.

        Args:
            output_path: Path to save results
        """
        try:
            # Prepare data for JSON serialization
            data = {
                "results": self.results,
                "summary": self.get_summary()
            }

            with open(output_path, "w") as f:
                json.dump(data, f, indent=2, default=str)

            print(f"Results saved to {output_path}")
        except Exception as e:
            print(f"Error saving results: {e}")

    def get_detailed_report(self) -> str:
        """
        Generate detailed text report.

        Returns:
            Formatted report string
        """
        lines = []
        lines.append("=== Metrics Summary ===\n")

        summary = self.get_summary()
        for metric, value in summary.items():
            lines.append(f"{metric}: {value:.4f}")

        lines.append("\n=== Per-Question Results ===\n")
        for qid, metrics in self.results.items():
            lines.append(f"\n{qid}:")
            for metric, value in metrics.items():
                lines.append(f"  {metric}: {value}")

        return "\n".join(lines)
