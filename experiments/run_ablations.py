"""Experiment runner for ablation studies."""

import os
import sys
import json
import yaml
import time
import argparse
from typing import List, Dict
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent import MemoryAgent, load_config
from src.utils.metrics import MetricsAggregator, hit_rate_at_k, mean_reciprocal_rank, semantic_similarity, estimate_cost
from src.utils.data_loader import load_questions, load_gold_answers, create_sample_questions_and_answers, prepare_corpus


def run_single_experiment(
    config: Dict,
    config_name: str,
    questions: List[Dict],
    gold_answers: Dict,
    metrics_aggregator: MetricsAggregator
) -> Dict:
    """
    Run agent on all questions with given config.

    Args:
        config: Configuration dictionary
        config_name: Name of configuration
        questions: List of questions
        gold_answers: Gold answers dictionary
        metrics_aggregator: Metrics aggregator instance

    Returns:
        Dictionary with results and aggregates
    """
    print(f"\n{'='*60}")
    print(f"Running experiment: {config_name}")
    print(f"{'='*60}")

    agent = MemoryAgent(config)
    results = []
    latencies = []
    total_input_tokens = 0
    total_output_tokens = 0

    for question_data in tqdm(questions, desc=f"Processing {config_name}"):
        qid = question_data.get("id")
        question = question_data.get("question")
        gold_chunks = question_data.get("gold_chunks", [])

        try:
            # Get answer
            response = agent.answer(question, session_id=f"{config_name}_{qid}")

            answer = response.get("answer", "")
            retrieved_chunks = response.get("retrieved_chunks", [])
            tokens_used = response.get("tokens_used", {})
            latency = response.get("latency", 0)

            # Calculate metrics
            retrieved_chunk_ids = [c.get("chunk_id", "") for c in retrieved_chunks]

            # Hit rate
            hit_rate = hit_rate_at_k(retrieved_chunk_ids, gold_chunks, k=5)

            # MRR
            mrr = mean_reciprocal_rank(retrieved_chunk_ids, gold_chunks)

            # Semantic similarity
            gold_answer = gold_answers.get(qid, "")
            sim = semantic_similarity(answer, gold_answer) if gold_answer else 0.0

            # Cost estimation
            input_tokens = tokens_used.get("input", 0)
            output_tokens = tokens_used.get("output", 0)
            cost = estimate_cost(input_tokens, output_tokens)

            # Store metrics
            metrics = {
                "question_id": qid,
                "hit_rate@5": hit_rate,
                "mrr": mrr,
                "semantic_similarity": sim,
                "latency": latency,
                "cost": cost,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "answer_length": len(answer),
                "num_retrieved": len(retrieved_chunks),
                "stm_context_length": response.get("stm_context_length", 0),
                "ltm_facts_count": response.get("ltm_facts_count", 0)
            }

            results.append(metrics)
            metrics_aggregator.add_result(qid, metrics)

            latencies.append(latency)
            total_input_tokens += input_tokens
            total_output_tokens += output_tokens

        except Exception as e:
            print(f"Error processing {qid}: {e}")
            continue

    # Aggregate results
    aggregates = {
        "total_questions": len(questions),
        "completed_questions": len(results),
        "hit_rate@5_mean": np.mean([r["hit_rate@5"] for r in results]) if results else 0,
        "mrr_mean": np.mean([r["mrr"] for r in results]) if results else 0,
        "semantic_similarity_mean": np.mean([r["semantic_similarity"] for r in results]) if results else 0,
        "latency_mean": np.mean(latencies) if latencies else 0,
        "latency_p95": np.percentile(latencies, 95) if latencies else 0,
        "total_cost": estimate_cost(total_input_tokens, total_output_tokens),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens
    }

    return {
        "config_name": config_name,
        "config": config,
        "results": results,
        "aggregates": aggregates
    }


def run_ablation_study(experiment_name: str, config_file: str) -> None:
    """
    Run multiple configurations and compare.

    Args:
        experiment_name: Name of ablation study
        config_file: Path to experiment config file
    """
    print(f"\n{'='*80}")
    print(f"ABLATION STUDY: {experiment_name}")
    print(f"{'='*80}")

    # Load experiment config
    with open(config_file, "r") as f:
        exp_config = yaml.safe_load(f)

    # Load questions and answers
    questions = load_questions("data/questions.json")
    gold_answers = load_gold_answers("data/gold_answers.json")

    if not questions or not gold_answers:
        # Create sample if not available
        questions, gold_answers = create_sample_questions_and_answers()
        os.makedirs("data", exist_ok=True)
        with open("data/questions.json", "w") as f:
            json.dump(questions, f, indent=2)
        with open("data/gold_answers.json", "w") as f:
            json.dump(gold_answers, f, indent=2)

    base_config = exp_config.get("base_config", {})
    configs = exp_config.get("configs", [])

    all_results = []
    metrics_agg = MetricsAggregator()

    for config_spec in configs:
        config_name = config_spec.get("name", "unknown")

        # Merge base config with specific config
        config = merge_configs(base_config, config_spec)

        # Run experiment
        result = run_single_experiment(config, config_name, questions, gold_answers, metrics_agg)
        all_results.append(result)

    # Save results
    save_results(all_results, experiment_name)

    # Generate plots
    generate_plots(all_results, experiment_name)

    # Print summary
    print_summary(all_results, experiment_name)


def merge_configs(base: Dict, override: Dict) -> Dict:
    """
    Merge override config into base config.

    Args:
        base: Base configuration
        override: Override specifications

    Returns:
        Merged configuration
    """
    result = json.loads(json.dumps(base))  # Deep copy

    for key, value in override.items():
        if key == "name":
            continue

        if isinstance(value, dict) and key in result and isinstance(result[key], dict):
            result[key].update(value)
        else:
            result[key] = value

    return result


def save_results(all_results: List[Dict], experiment_name: str) -> None:
    """
    Save experiment results to JSON.

    Args:
        all_results: List of results
        experiment_name: Name of experiment
    """
    os.makedirs("experiments/results", exist_ok=True)

    output_file = f"experiments/results/ablation_{experiment_name}.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nResults saved to {output_file}")


def generate_plots(all_results: List[Dict], experiment_name: str) -> None:
    """
    Generate comparison plots.

    Args:
        all_results: List of results
        experiment_name: Name of experiment
    """
    os.makedirs("experiments/results/plots", exist_ok=True)

    # Extract data for plotting
    config_names = [r["config_name"] for r in all_results]
    hit_rates = [r["aggregates"]["hit_rate@5_mean"] for r in all_results]
    mrrs = [r["aggregates"]["mrr_mean"] for r in all_results]
    similarities = [r["aggregates"]["semantic_similarity_mean"] for r in all_results]
    latencies = [r["aggregates"]["latency_mean"] for r in all_results]
    costs = [r["aggregates"]["total_cost"] for r in all_results]

    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Ablation Study: {experiment_name}", fontsize=16, fontweight="bold")

    # Plot 1: Hit Rate
    axes[0, 0].bar(config_names, hit_rates, color="steelblue")
    axes[0, 0].set_ylabel("Hit Rate @ 5")
    axes[0, 0].set_title("Retrieval Hit Rate")
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].tick_params(axis="x", rotation=45)

    # Plot 2: MRR
    axes[0, 1].bar(config_names, mrrs, color="coral")
    axes[0, 1].set_ylabel("Mean Reciprocal Rank")
    axes[0, 1].set_title("Ranking Quality")
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].tick_params(axis="x", rotation=45)

    # Plot 3: Semantic Similarity
    axes[0, 2].bar(config_names, similarities, color="seagreen")
    axes[0, 2].set_ylabel("Cosine Similarity")
    axes[0, 2].set_title("Answer Quality")
    axes[0, 2].set_ylim([0, 1])
    axes[0, 2].tick_params(axis="x", rotation=45)

    # Plot 4: Latency
    axes[1, 0].bar(config_names, latencies, color="purple")
    axes[1, 0].set_ylabel("Latency (seconds)")
    axes[1, 0].set_title("Response Time")
    axes[1, 0].tick_params(axis="x", rotation=45)

    # Plot 5: Cost
    axes[1, 1].bar(config_names, costs, color="orange")
    axes[1, 1].set_ylabel("Cost ($)")
    axes[1, 1].set_title("Estimated Cost")
    axes[1, 1].tick_params(axis="x", rotation=45)

    # Plot 6: Comprehensive comparison (normalized)
    x_pos = np.arange(len(config_names))
    width = 0.15

    # Normalize metrics to 0-1 scale
    max_hit_rate = max(hit_rates) if max(hit_rates) > 0 else 1
    max_mrr = max(mrrs) if max(mrrs) > 0 else 1
    max_sim = max(similarities) if max(similarities) > 0 else 1
    max_latency = max(latencies) if max(latencies) > 0 else 1
    max_cost = max(costs) if max(costs) > 0 else 1

    norm_hit = [h / max_hit_rate for h in hit_rates]
    norm_mrr = [m / max_mrr for m in mrrs]
    norm_sim = [s / max_sim for s in similarities]
    norm_latency = [1 - (l / max_latency) for l in latencies]  # Inverse: lower is better
    norm_cost = [1 - (c / max_cost) for c in costs]  # Inverse: lower is better

    axes[1, 2].bar(x_pos - 2*width, norm_hit, width, label="Hit Rate", color="steelblue")
    axes[1, 2].bar(x_pos - width, norm_mrr, width, label="MRR", color="coral")
    axes[1, 2].bar(x_pos, norm_sim, width, label="Similarity", color="seagreen")
    axes[1, 2].bar(x_pos + width, norm_latency, width, label="Speed", color="purple")
    axes[1, 2].bar(x_pos + 2*width, norm_cost, width, label="Cost", color="orange")

    axes[1, 2].set_ylabel("Normalized Score")
    axes[1, 2].set_title("Overall Comparison (Normalized)")
    axes[1, 2].set_xticks(x_pos)
    axes[1, 2].set_xticklabels(config_names, rotation=45)
    axes[1, 2].legend()

    plt.tight_layout()
    plt.savefig(f"experiments/results/plots/ablation_{experiment_name}.png", dpi=300, bbox_inches="tight")
    print(f"Plot saved to experiments/results/plots/ablation_{experiment_name}.png")
    plt.close()


def print_summary(all_results: List[Dict], experiment_name: str) -> None:
    """
    Print summary of results.

    Args:
        all_results: List of results
        experiment_name: Name of experiment
    """
    print(f"\n{'='*80}")
    print(f"SUMMARY: {experiment_name}")
    print(f"{'='*80}\n")

    for result in all_results:
        config_name = result["config_name"]
        agg = result["aggregates"]

        print(f"{config_name}:")
        print(f"  Hit Rate @ 5:         {agg['hit_rate@5_mean']:.4f}")
        print(f"  MRR:                  {agg['mrr_mean']:.4f}")
        print(f"  Semantic Similarity:  {agg['semantic_similarity_mean']:.4f}")
        print(f"  Latency (mean):       {agg['latency_mean']:.4f}s")
        print(f"  Latency (p95):        {agg['latency_p95']:.4f}s")
        print(f"  Total Cost:           ${agg['total_cost']:.4f}")
        print(f"  Input Tokens:         {agg['total_input_tokens']}")
        print(f"  Output Tokens:        {agg['total_output_tokens']}")
        print()


def main():
    """Run all ablation studies."""
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument(
        "--experiment",
        type=str,
        choices=["chunk_size", "chunking_strategy", "embeddings", "memory_policy", "all"],
        default="all",
        help="Which ablation to run"
    )
    args = parser.parse_args()

    # Prepare data and corpus
    print("Preparing data and corpus...")
    prepare_corpus()

    ablations = {
        "chunk_size": "experiments/configs/exp_a_chunk_size.yaml",
        "chunking_strategy": "experiments/configs/exp_b_chunking.yaml",
        "embeddings": "experiments/configs/exp_c_embeddings.yaml",
        "memory_policy": "experiments/configs/exp_d_memory.yaml"
    }

    if args.experiment == "all":
        for exp_name, config_file in ablations.items():
            run_ablation_study(exp_name, config_file)
    else:
        config_file = ablations.get(args.experiment)
        if config_file:
            run_ablation_study(args.experiment, config_file)
        else:
            print(f"Unknown experiment: {args.experiment}")


if __name__ == "__main__":
    main()
