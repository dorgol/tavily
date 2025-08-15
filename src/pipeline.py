import time
import json
import os
import uuid
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from summarization_strategies import STRATEGIES
from evaluation.quality_evaluation import calculate_quality_metrics, calculate_composite_quality_score


@dataclass
class StrategyConfig:
    """Configuration for a strategy execution"""
    strategy_name: str
    model: Optional[str] = None
    prompt: Optional[str] = None
    config_id: Optional[str] = None  # For tracking different configs

    def __post_init__(self):
        if self.config_id is None:
            # Generate ID from strategy + model
            model_part = self.model.replace('-', '_') if self.model else 'default'
            self.config_id = f"{self.strategy_name}_{model_part}"


@dataclass
class EvaluationInput:
    """Input data for evaluation"""
    text: str
    input_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.input_id is None:
            self.input_id = f"input_{uuid.uuid4().hex[:8]}"
        if self.metadata is None:
            self.metadata = {}


@dataclass
class EvaluationConfig:
    """Configuration for evaluation runs"""
    latency_runs: int = 1
    warmup_runs: int = 0
    max_chars: int = 1200
    fast_mode: bool = False
    experiment_id: Optional[str] = None

    def __post_init__(self):
        if self.experiment_id is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.experiment_id = f"exp_{timestamp}"


class EvaluationPipeline:
    """Main evaluation pipeline for summarization strategies"""

    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or EvaluationConfig()
        self.results = []

    def measure_strategy_performance(self, strategy_config: StrategyConfig, input_text: str) -> Dict[str, Any]:
        """Measure latency and collect cost/response for a strategy"""

        if strategy_config.strategy_name not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy_config.strategy_name}")

        strategy_func = STRATEGIES[strategy_config.strategy_name]

        # Warmup runs (if configured)
        for _ in range(self.config.warmup_runs):
            try:
                # Call with model/prompt if API strategy
                if strategy_config.model or strategy_config.prompt:
                    strategy_func(input_text, strategy_config.model, strategy_config.prompt)
                else:
                    strategy_func(input_text)
            except Exception:
                pass  # Ignore warmup failures

        # Measurement runs for latency
        latencies = []
        responses = []

        for run in range(self.config.latency_runs):
            start_time = time.perf_counter()
            try:
                # Call with model/prompt if API strategy
                if strategy_config.model or strategy_config.prompt:
                    response = strategy_func(input_text, strategy_config.model, strategy_config.prompt)
                else:
                    response = strategy_func(input_text)

                latency_ms = (time.perf_counter() - start_time) * 1000

                latencies.append(latency_ms)
                responses.append(response)

            except Exception as e:
                # Handle individual run failures
                print(f"Run {run + 1} failed for {strategy_config.strategy_name}: {e}")
                continue

        if not latencies:
            raise Exception(f"All runs failed for strategy {strategy_config.strategy_name}")

        # Use response from the fastest run (most representative)
        fastest_idx = latencies.index(min(latencies))
        best_response = responses[fastest_idx]

        # Calculate latency statistics
        latency_stats = {
            'mean_ms': np.mean(latencies),
            'p95_ms': np.percentile(latencies, 95) if len(latencies) > 1 else latencies[0],
            'min_ms': np.min(latencies),
            'max_ms': np.max(latencies),
            'std_ms': np.std(latencies) if len(latencies) > 1 else 0.0
        }

        # Calculate average cost across all runs
        total_cost = sum(resp.usage.cost_usd for resp in responses)
        avg_cost = total_cost / len(responses)

        # Calculate average tokens (for analysis)
        avg_input_tokens = np.mean([resp.usage.input_tokens for resp in responses])
        avg_output_tokens = np.mean([resp.usage.output_tokens for resp in responses])

        return {
            'response': best_response,
            'latency_stats': latency_stats,
            'cost_metrics': {
                'avg_cost_usd': avg_cost,
                'total_cost_usd': total_cost,
                'avg_input_tokens': avg_input_tokens,
                'avg_output_tokens': avg_output_tokens
            },
            'measurement_runs': len(latencies),
            'success_rate': len(latencies) / self.config.latency_runs
        }

    def evaluate_single(self, input_data: EvaluationInput, strategy_config: StrategyConfig) -> Dict[str, Any]:
        """Evaluate a single strategy config on single input"""

        try:
            # Measure strategy performance
            perf_data = self.measure_strategy_performance(strategy_config, input_data.text)

            if not perf_data:
                raise Exception("Performance measurement failed")

            response = perf_data['response']
            original_summary = response.content

            # Apply length limit for compliance (but measure quality on original)
            summary = original_summary[:self.config.max_chars] if len(
                original_summary) > self.config.max_chars else original_summary

            # Measure quality (post-process)
            quality_metrics = calculate_quality_metrics(
                input_data.text,
                original_summary,
                fast_mode=self.config.fast_mode
            )
            composite_quality = calculate_composite_quality_score(quality_metrics)

            # Build result according to our schema
            result = {
                # Experiment metadata
                'experiment_id': self.config.experiment_id,
                'timestamp': datetime.now().isoformat(),

                # Input data
                'input_id': input_data.input_id,
                'input_text': input_data.text,
                'input_length': len(input_data.text),
                'input_metadata': input_data.metadata,

                # Strategy configuration
                'strategy_name': strategy_config.strategy_name,
                'model': strategy_config.model,
                'prompt': strategy_config.prompt,
                'config_id': strategy_config.config_id,
                'max_chars': self.config.max_chars,
                'latency_runs': self.config.latency_runs,

                # Output
                'summary': summary,  # Truncated version (compliant)
                'summary_length': len(summary),
                'original_summary': original_summary,  # Full version (for analysis)
                'original_length': len(original_summary),
                'was_truncated': len(original_summary) > self.config.max_chars,

                # Performance metrics
                'latency_ms': perf_data['latency_stats']['mean_ms'],
                'latency_p95_ms': perf_data['latency_stats']['p95_ms'],
                'latency_min_ms': perf_data['latency_stats']['min_ms'],
                'latency_max_ms': perf_data['latency_stats']['max_ms'],
                'latency_std_ms': perf_data['latency_stats']['std_ms'],

                'cost_usd': perf_data['cost_metrics']['avg_cost_usd'],
                'total_cost_usd': perf_data['cost_metrics']['total_cost_usd'],
                'input_tokens': perf_data['cost_metrics']['avg_input_tokens'],
                'output_tokens': perf_data['cost_metrics']['avg_output_tokens'],

                # Quality scores
                'quality_scores': quality_metrics,
                'composite_quality_score': composite_quality,

                # Status
                'success': True,
                'error_message': None,
                'measurement_runs': perf_data['measurement_runs'],
                'success_rate': perf_data['success_rate']
            }

            return result

        except Exception as e:
            # Return error result
            return {
                'experiment_id': self.config.experiment_id,
                'timestamp': datetime.now().isoformat(),
                'input_id': input_data.input_id,
                'strategy_name': strategy_config.strategy_name,
                'config_id': strategy_config.config_id,
                'success': False,
                'error_message': str(e),
                'summary': '',
                'composite_quality_score': 0.0
            }


    def evaluate_strategies(self, input_data: EvaluationInput, strategy_configs: List[StrategyConfig]) -> List[
        Dict[str, Any]]:
        """Evaluate multiple strategy configs on single input"""

        results = []

        print(f"📄 Evaluating input: {input_data.input_id}")
        print(f"📏 Input length: {len(input_data.text)} characters")

        for strategy_config in strategy_configs:
            print(f"Testing {strategy_config.config_id}...")

            result = self.evaluate_single(input_data, strategy_config)
            results.append(result)

            # Quick feedback
            if result['success']:
                print(
                    f"{result['latency_ms']:.1f}ms | ${result['cost_usd']:.6f} | Q:{result['composite_quality_score']:.3f}")
            else:
                print(f"{result['error_message']}")

        return results

    def evaluate_strategies_parallel(self, input_data: EvaluationInput, strategy_configs: List[StrategyConfig],
                                     max_workers=os.cpu_count()//2) -> List[Dict[str, Any]]:
        """Evaluate multiple strategy configs on single input - PARALLEL VERSION"""

        print(f"📄 Evaluating input: {input_data.input_id} (PARALLEL)")
        print(f"📏 Input length: {len(input_data.text)} characters")

        def evaluate_single_safe(strategy_config):
            try:
                return self.evaluate_single(input_data, strategy_config)
            except Exception as e:
                print(f"❌ {strategy_config.config_id} failed: {e}")
                return {
                    'experiment_id': self.config.experiment_id,
                    'strategy_name': strategy_config.strategy_name,
                    'config_id': strategy_config.config_id,
                    'success': False,
                    'error_message': str(e)
                }

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(evaluate_single_safe, strategy_configs))

        # Quick feedback
        for result in results:
            if result['success']:
                print(
                    f"✅ {result['config_id']}: {result['latency_ms']:.1f}ms | ${result['cost_usd']:.6f} | Q:{result['composite_quality_score']:.3f}")
            else:
                print(f"❌ {result['config_id']}: {result.get('error_message', 'Unknown error')}")

        return results

    def evaluate_dataset(self, inputs: List[EvaluationInput], strategy_configs: List[StrategyConfig]) -> List[
        Dict[str, Any]]:
        """Evaluate multiple strategy configs on multiple inputs"""

        all_results = []

        print(f"Starting evaluation: {self.config.experiment_id}")
        print(f"Dataset: {len(inputs)} inputs")
        print(f"Strategy configs: {len(strategy_configs)} configs")
        print(f"Latency runs: {self.config.latency_runs}")
        print(f"Max chars: {self.config.max_chars}")

        for i, input_data in enumerate(inputs):
            print(f"\n{'=' * 60}")
            print(f"Processing input {i + 1}/{len(inputs)}")

            strategy_results = self.evaluate_strategies(input_data, strategy_configs)
            all_results.extend(strategy_results)

        self.results = all_results
        return all_results

    @staticmethod
    def save_results(results: List[Dict[str, Any]], filename: str, output_dir: str = "results"):
        """Save results to JSON Lines format in specified directory"""
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Create full path
        filepath = os.path.join(output_dir, filename)

        with open(filepath, 'w') as f:
            for result in results:
                f.write(json.dumps(result) + '\n')

        print(f"Results saved to {filepath}")
        print(f"Total evaluations: {len(results)}")
        successful = sum(1 for r in results if r['success'])
        print(f"Successful: {successful}/{len(results)} ({successful / len(results) * 100:.1f}%)")

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics from last evaluation"""

        if not self.results:
            return {}

        successful_results = [r for r in self.results if r['success']]

        if not successful_results:
            return {'error': 'No successful evaluations'}

        # Group by strategy
        by_strategy = {}
        for result in successful_results:
            strategy = result['strategy_name']
            if strategy not in by_strategy:
                by_strategy[strategy] = []
            by_strategy[strategy].append(result)

        # Calculate stats per strategy
        strategy_stats = {}
        for strategy, results in by_strategy.items():
            strategy_stats[strategy] = {
                'count': len(results),
                'avg_latency_ms': np.mean([r['latency_ms'] for r in results]),
                'avg_cost_usd': np.mean([r['cost_usd'] for r in results]),
                'avg_quality': np.mean([r['composite_quality_score'] for r in results]),
                'success_rate': np.mean([r['success_rate'] for r in results])
            }

        return {
            'total_evaluations': len(self.results),
            'successful_evaluations': len(successful_results),
            'by_strategy': strategy_stats
        }


# Convenience functions for easy usage
def evaluate_single_sample(text: str, baseline: str, strategies: List[str],
                           config: Optional[EvaluationConfig] = None) -> List[Dict[str, Any]]:
    """Quick evaluation of single sample"""

    pipeline = EvaluationPipeline(config)
    input_data = EvaluationInput(text=text)

    # Convert strategy names to StrategyConfig objects
    strategy_configs = [StrategyConfig(strategy_name=name) for name in strategies]

    return pipeline.evaluate_strategies(input_data, strategy_configs)


def evaluate_multiple_samples(texts: List[str], baselines: List[str], strategies: List[str],
                              config: Optional[EvaluationConfig] = None) -> List[Dict[str, Any]]:
    """Quick evaluation of multiple samples"""

    pipeline = EvaluationPipeline(config)

    inputs = [
        EvaluationInput(text=text)
        for text, baseline in zip(texts, baselines)
    ]

    # Convert strategy names to StrategyConfig objects
    strategy_configs = [StrategyConfig(strategy_name=name) for name in strategies]

    return pipeline.evaluate_dataset(inputs, strategy_configs)

# Example usage
if __name__ == "__main__":
    # Sample data
    sample_text = """
    Artificial intelligence (AI) refers to the simulation of human intelligence in machines 
    that are programmed to think like humans and mimic their actions. The term may also be 
    applied to any machine that exhibits traits associated with a human mind such as learning 
    and problem-solving. AI has become increasingly important in modern technology.
    """

    baseline = "AI simulates human intelligence in machines for learning and problem-solving in modern technology."

    # Test all strategies
    strategies_to_test = [
        'tfidf_extractive',
        'textrank_extractive',
        'bart_abstractive',
        't5_abstractive',
        'gpt_abstractive',
        'claude_abstractive',
        'hybrid_polish'
    ]

    # Run evaluation
    config = EvaluationConfig(latency_runs=2, max_chars=200)  # Quick test
    results = evaluate_single_sample(sample_text, baseline, strategies_to_test, config)

    # Save results
    pipeline = EvaluationPipeline(config)
    pipeline.save_results(results, f"test_evaluation_{config.experiment_id}.jsonl")

    print("\n📊 Summary Stats:")
    pipeline.results = results
    stats = pipeline.get_summary_stats()
    print(json.dumps(stats, indent=2))
