from typing import Dict

# Cost models (USD per 1k tokens)
COST_MODELS = {
    'openai_gpt35': {'input': 0.0015, 'output': 0.002},
    'anthropic_haiku': {'input': 0.00025, 'output': 0.00125},
    'local_compute': 0.0
}


def estimate_tokens(text: str) -> int:
    """Rough token estimation (1 token ≈ 4 characters)"""
    return len(text) // 4


def calculate_cost(strategy_name: str, input_text: str, output_text: str) -> Dict[str, float]:
    """Calculate cost for a strategy run"""

    input_tokens = estimate_tokens(input_text)
    output_tokens = estimate_tokens(output_text)

    if 'gpt' in strategy_name:
        model_costs = COST_MODELS['openai_gpt35']
        total_cost = (input_tokens * model_costs['input'] + output_tokens * model_costs['output']) / 1000

    elif 'claude' in strategy_name:
        model_costs = COST_MODELS['anthropic_haiku']
        total_cost = (input_tokens * model_costs['input'] + output_tokens * model_costs['output']) / 1000

    else:
        # Local models (extractive, BART, T5)
        total_cost = 0.0

    return {
        'cost_usd': total_cost,
        'input_tokens': input_tokens,
        'output_tokens': output_tokens,
        'total_tokens': input_tokens + output_tokens
    }


def calculate_scaling_costs(cost_per_summary: float, volumes=None) -> Dict[
    str, float]:
    """Calculate costs at different scales"""
    if volumes is None:
        volumes = [1000, 10000, 100000, 1000000]
    return {
        f'cost_per_{volume}_summaries': cost_per_summary * volume
        for volume in volumes
    }
