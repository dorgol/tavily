import time
import numpy as np
from typing import Dict, List, Any
from dataclasses import dataclass

from ..summarization_strategies import STRATEGIES
from quality_evaluation import calculate_quality_metrics, calculate_composite_quality_score


@dataclass
class EvaluationResult:
    """Single strategy result on single text"""
    strategy_name: str
    success: bool
    summary: str
    latency_ms: float
    cost_usd: float
    quality_score: float
    error_message: str = None


class StrategyEvaluator:
    """Evaluates summarization strategies on quality, latency, and cost"""

    def __init__(self, latency_runs: int = 3):
        self.latency_runs = latency_runs

    def evaluate_strategy(self, strategy_name: str, text: str, baseline_summary: str) -> EvaluationResult:
        """Evaluate single strategy on single text"""

        if strategy_name not in STRATEGIES:
            return EvaluationResult(
                strategy_name=strategy_name,
                success=False,
                summary="",
                latency_ms=0.0,
                cost_usd=0.0,
                quality_score=0.0,
                error_message=f"Unknown strategy: {strategy_name}"
            )

        strategy_func = STRATEGIES[strategy_name]

        try:
            # Measure latency over multiple runs
            latencies = []
            summaries = []
            costs = []

            for run in range(self.latency_runs):
                # Time the strategy
                start_time = time.perf_counter()
                response = strategy_func(text)  # Now returns LLMResponse
                latency = (time.perf_counter() - start_time) * 1000  # ms

                latencies.append(latency)
                summaries.append(response.content)
                costs.append(response.usage.cost_usd)

            # Use summary from fastest run
            fastest_idx = latencies.index(min(latencies))
            best_summary = summaries[fastest_idx]
            mean_latency = np.mean(latencies)
            avg_cost = np.mean(costs)  # Average cost per summary

            # Measure quality (post-process)
            quality_breakdown = calculate_quality_metrics(text, best_summary, baseline_summary)
            quality_score = calculate_composite_quality_score(quality_breakdown)

            return EvaluationResult(
                strategy_name=strategy_name,
                success=True,
                summary=best_summary,
                latency_ms=mean_latency,
                cost_usd=avg_cost,
                quality_score=quality_score
            )

        except Exception as e:
            return EvaluationResult(
                strategy_name=strategy_name,
                success=False,
                summary="",
                latency_ms=0.0,
                cost_usd=0.0,
                quality_score=0.0,
                error_message=str(e)
            )

    def evaluate_all_strategies(self, texts: List[str], baseline_summaries: List[str]) -> Dict[
        str, List[EvaluationResult]]:
        """Evaluate all strategies on dataset"""

        results = {}

        print(f"🔍 Evaluating {len(STRATEGIES)} strategies on {len(texts)} samples...")

        for strategy_name in STRATEGIES.keys():
            print(f"\n🔄 Testing {strategy_name}...")
            strategy_results = []

            for i, (text, baseline) in enumerate(zip(texts, baseline_summaries)):
                print(f"  📄 Sample {i + 1}/{len(texts)}")

                result = self.evaluate_strategy(strategy_name, text, baseline)
                strategy_results.append(result)

                # Quick feedback
                if result.success:
                    print(f"    ✅ {result.latency_ms:.1f}ms | ${result.cost_usd:.6f} | Q:{result.quality_score:.3f}")
                else:
                    print(f"    ❌ {result.error_message}")

            results[strategy_name] = strategy_results

        return results


def run_evaluation(sample_texts: List[str], baseline_summaries: List[str], latency_runs: int = 3):
    """Run evaluation and return results"""

    evaluator = StrategyEvaluator(latency_runs=latency_runs)
    results = evaluator.evaluate_all_strategies(sample_texts, baseline_summaries)

    return results


# Example usage
if __name__ == "__main__":
    # Sample data for testing
    sample_texts = [
        "This is a sample text for testing summarization strategies. It contains multiple sentences and should be long enough to test the various approaches we have implemented."
    ]

    baseline_summaries = [
        "Sample text for testing summarization strategies with multiple sentences."
    ]

    # Run evaluation
    results = run_evaluation(sample_texts, baseline_summaries, latency_runs=2)

    # Print results
    for strategy_name, strategy_results in results.items():
        result = strategy_results[0]  # First sample
        if result.success:
            print(f"{strategy_name}: {result.latency_ms:.1f}ms | ${result.cost_usd:.6f} | Q:{result.quality_score:.3f}")