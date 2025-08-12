import time
import numpy as np
from typing import Dict, Callable
from summarization_strategies import STRATEGIES


def measure_single_run(strategy_func: Callable, text: str, max_chars: int = 1200) -> float:
    """Measure latency for single strategy run"""
    start_time = time.time()
    _ = strategy_func(text, max_chars)
    end_time = time.time()
    return (end_time - start_time) * 1000  # Return milliseconds


def measure_latency(strategy_name: str, text: str, n_runs: int = 5, max_chars: int = 1200) -> Dict[str, float]:
    """Measure latency statistics for a strategy"""

    if strategy_name not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    strategy_func = STRATEGIES[strategy_name]
    latencies = []

    for _ in range(n_runs):
        try:
            latency_ms = measure_single_run(strategy_func, text, max_chars)
            latencies.append(latency_ms)
        except Exception as e:
            print(f"Latency measurement failed for {strategy_name}: {e}")
            # Skip failed runs
            continue

    if not latencies:
        return {
            'mean_latency_ms': 0.0,
            'median_latency_ms': 0.0,
            'p95_latency_ms': 0.0,
            'p99_latency_ms': 0.0,
            'std_latency_ms': 0.0,
            'successful_runs': 0
        }

    return {
        'mean_latency_ms': np.mean(latencies),
        'median_latency_ms': np.median(latencies),
        'p95_latency_ms': np.percentile(latencies, 95),
        'p99_latency_ms': np.percentile(latencies, 99),
        'std_latency_ms': np.std(latencies),
        'successful_runs': len(latencies)
    }