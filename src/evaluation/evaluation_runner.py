from typing import Dict, List, Any
from strategies_config import STRATEGIES
from latency_evaluation import measure_latency
from cost_evaluation import calculate_cost, calculate_scaling_costs
from quality_evaluation import calculate_quality_metrics, calculate_composite_quality_score
import time
import numpy as np


def evaluate_strategy_complete(strategy_name: str, source_text: str, baseline_summary: str,
                               latency_runs: int = 5) -> Dict[str, Any]:
    """Complete evaluation of a single strategy on single text"""

    # Single run for summary generation
    start_time = time.time()
    try:
        summary = STRATEGIES[strategy_name](source_text, max_chars=1200)
        success = True
        error_msg = None
    except Exception as e:
        summary = f"ERROR: {str(e)}"
        success = False
        error_msg = str(e)

    if not success:
        return {
            'strategy_name': strategy_name,
            'success': False,
            'error_msg': error_msg,
            'summary': summary
        }

    # Evaluate all dimensions
    latency_metrics = measure_latency(strategy_name, source_text, latency_runs)
    cost_metrics = calculate_cost(strategy_name, source_text, summary)
    quality_metrics = calculate_quality_metrics(source_text, summary, baseline_summary)

    # Calculate composite scores
    composite_quality = calculate_composite_quality_score(quality_metrics)
    scaling_costs = calculate_scaling_costs(cost_metrics['cost_usd'])

    return {
        'strategy_name': strategy_name,
        'success': True,
        'summary': summary,
        'latency_metrics': latency_metrics,
        'cost_metrics': {**cost_metrics, **scaling_costs},
        'quality_metrics': quality_metrics,
        'composite_quality_score': composite_quality
    }


def evaluate_all_strategies(texts: List[str], baseline_summaries: List[str],
                            latency_runs: int = 5) -> Dict[str, List[Dict]]:
    """Evaluate all strategies on dataset"""

    results = {strategy_name: [] for strategy_name in STRATEGIES.keys()}

    print(f"Evaluating {len(STRATEGIES)} strategies on {len(texts)} samples...")

    for i, (text, baseline) in enumerate(zip(texts, baseline_summaries)):
        print(f"\nSample {i + 1}/{len(texts)}")

        for strategy_name in STRATEGIES.keys():
            print(f"  Testing {strategy_name}...")

            try:
                result = evaluate_strategy_complete(strategy_name, text, baseline, latency_runs)
                results[strategy_name].append(result)

                # Quick feedback
                if result['success']:
                    latency = result['latency_metrics']['mean_latency_ms']
                    cost = result['cost_metrics']['cost_usd']
                    quality = result['composite_quality_score']
                    print(f"    ✓ {latency:.1f}ms, ${cost:.6f}, Q:{quality:.3f}")
                else:
                    print(f"    ✗ {result['error_msg']}")

            except Exception as e:
                print(f"    ✗ Evaluation failed: {e}")
                results[strategy_name].append({
                    'strategy_name': strategy_name,
                    'success': False,
                    'error_msg': str(e)
                })

    return results


def aggregate_strategy_performance(strategy_results: List[Dict]) -> Dict[str, Any]:
    """Aggregate performance across all samples for a strategy"""

    successful_runs = [r for r in strategy_results if r['success']]

    if not successful_runs:
        return {
            'success_rate': 0.0,
            'total_samples': len(strategy_results)
        }

    # Aggregate each metric type
    latency_aggregated = {
        'mean_latency_ms': np.mean([r['latency_metrics']['mean_latency_ms'] for r in successful_runs]),
        'mean_p95_latency_ms': np.mean([r['latency_metrics']['p95_latency_ms'] for r in successful_runs])
    }

    cost_aggregated = {
        'mean_cost_per_summary': np.mean([r['cost_metrics']['cost_usd'] for r in successful_runs]),
        'total_cost': np.sum([r['cost_metrics']['cost_usd'] for r in successful_runs])
    }

    quality_aggregated = {
        'mean_composite_quality': np.mean([r['composite_quality_score'] for r in successful_runs]),
        'quality_std': np.std([r['composite_quality_score'] for r in successful_runs])
    }

    return {
        'success_rate': len(successful_runs) / len(strategy_results),
        'total_samples': len(strategy_results),
        'successful_samples': len(successful_runs),
        'latency_performance': latency_aggregated,
        'cost_performance': cost_aggregated,
        'quality_performance': quality_aggregated
    }
