import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
from cleaning import clean_content

from pipeline import EvaluationInput, StrategyConfig, EvaluationConfig, EvaluationPipeline


def load_data_from_json(json_file, max_samples=5):
    """Load and clean data from JSON file"""

    # Load DataFrame
    df = pd.read_json("summaries_1k.json")

    if "data" in df.columns:
        df = pd.json_normalize(df["data"])
    print(f"Loaded {len(df)} rows from {json_file}")

    # Take sample
    sample_df = df.head(max_samples)

    inputs = []

    for i, row in sample_df.iterrows():
        # Clean the raw content
        cleaned_text = clean_content(row['markdown_content'])

        # Create evaluation input
        input_data = EvaluationInput(
            text=cleaned_text,
            input_id=f"sample_{i}",
            metadata={
                'url': row['url'],
                'original_length': len(row['markdown_content']),
                'cleaned_length': len(cleaned_text)
            }
        )
        inputs.append(input_data)

        print(f"  Sample {i}: {len(cleaned_text)} chars (cleaned from {len(row['markdown_content'])})")

    return inputs


# Model & Prompt Configurations
def create_test_configs():
    """Create comprehensive test configurations"""

    # Different prompts to test
    prompts = {
        'concise': "Summarize this text concisely in under 200 words: {text}",
        'detailed': "Create a comprehensive summary covering all key points: {text}",
        'professional': "Write a professional summary for business use: {text}"
    }

    configs = []

    # GPT Models
    for model in ["gpt-3.5-turbo", "gpt-4o-mini"]:
        for prompt_name, prompt in prompts.items():
            configs.append(StrategyConfig(
                "gpt_abstractive",
                model,
                prompt,
                f"gpt_{model.replace('-', '_')}_{prompt_name}"
            ))

    # Claude Models
    for model in ["claude-3-haiku-20240307", "claude-sonnet-4-20250514"]:
        for prompt_name, prompt in prompts.items():
            configs.append(StrategyConfig(
                "claude_abstractive",
                model,
                prompt,
                f"claude_{model.replace('-', '_')}_{prompt_name}"
            ))

    # Add baseline strategies (no model/prompt variations)
    configs.extend([
        StrategyConfig("tfidf_extractive"),
        StrategyConfig("textrank_extractive"),
    ])

    return configs


def run_comprehensive_evaluation(json_file, max_samples=5, output_file=None):
    """Run evaluation with dataset coverage first - max_samples = total evaluations"""

    # Load data (take more samples than max_samples so we have options)
    inputs = load_data_from_json(json_file, max_samples * 2)

    # Create configurations
    configs = create_test_configs()

    print(f"\n🚀 Starting comprehensive evaluation:")
    print(f"📊 Available samples: {len(inputs)}")
    print(f"🔧 Available configurations: {len(configs)}")
    print(f"📈 Target evaluations: {max_samples}")

    pipeline = EvaluationPipeline(EvaluationConfig(latency_runs=1, fast_mode=False))

    # Create exactly max_samples combinations, ensuring coverage
    evaluation_combinations = []

    for i in range(max_samples):
        input_data = inputs[i % len(inputs)]
        config = configs[i % len(configs)]
        evaluation_combinations.append((input_data, config))

    print(f"   Created {len(evaluation_combinations)} sample-method pairs")
    print(f"   Samples used: {len(set(combo[0].input_id for combo in evaluation_combinations))}")
    print(f"   Methods used: {len(set(combo[1].config_id for combo in evaluation_combinations))}")

    # Process each combination
    all_results = []
    for i, (input_data, config) in enumerate(evaluation_combinations):
        print(f"\n📄 Evaluation {i + 1}/{max_samples}: {input_data.input_id} → {config.config_id}")

        result = pipeline.evaluate_single(input_data, config)
        all_results.append(result)

        if result['success']:
            print(
                f"  ✅ {result['latency_ms']:.1f}ms | ${result['cost_usd']:.6f} | Q:{result['composite_quality_score']:.3f}")
        else:
            print(f"  ❌ {result.get('error_message', 'Failed')}")

    results = all_results
    pipeline.results = results

    # Save results
    if output_file is None:
        output_file = f"comprehensive_evaluation_{pipeline.config.experiment_id}.jsonl"

    pipeline.save_results(results, output_file)

    return results, pipeline


if __name__ == "__main__":
    results, pipeline = run_comprehensive_evaluation("summaries_1k.json", max_samples=2)

    # Quick stats
    print(f"Pipeline results length: {len(pipeline.results)}")
    print(f"Results length: {len(results)}")
    stats = pipeline.get_summary_stats()

    print("\n📊 Quick Stats:")
    print(f"Total evaluations: {stats['total_evaluations']}")
    print(f"Success rate: {stats['successful_evaluations']}/{stats['total_evaluations']}")
