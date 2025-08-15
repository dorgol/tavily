import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from typing import Dict, List
import re
import json
from dotenv import load_dotenv

from llm_providers.openai_provider import OpenAIProvider
from llm_providers.anthropic_provider import AnthropicProvider

try:
    from rouge_score import rouge_scorer

    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("rouge-score not available. Using simple word overlap instead.")

load_dotenv()


def evaluate_with_llm(source_text: str, summary: str, provider: str = "openai") -> Dict[str, float]:
    """
    Single LLM call to evaluate multiple summarization dimensions
    Returns scores for: factual_accuracy, coherence, relevance, conciseness, readability
    """

    evaluation_prompt = f"""
You are an expert evaluator of text summarization quality. Evaluate the following summary against the source text across 5 dimensions.

SOURCE TEXT:
{source_text[:2000]}  # Limit to avoid token limits

SUMMARY TO EVALUATE:
{summary}

Rate each dimension on a scale of 0.0 to 1.0 (where 1.0 is perfect):

1. FACTUAL_ACCURACY: Does the summary contain accurate information from the source? Are there any factual errors or hallucinations?

2. COHERENCE: Is the summary well-structured with logical flow? Do ideas connect smoothly?

3. RELEVANCE: Does the summary focus on the most important information from the source? Avoids unnecessary details?

4. CONCISENESS: Is the summary appropriately brief while capturing essential information? Not verbose or redundant?

5. READABILITY: Is the summary clear and easy to understand? Good sentence structure and word choice?

IMPORTANT: Respond with ONLY a valid JSON object in this exact format:
{{
    "factual_accuracy": 0.85,
    "coherence": 0.92,
    "relevance": 0.78,
    "conciseness": 0.88,
    "readability": 0.90
}}

DO NOT include any explanation or text outside the JSON.
"""

    try:
        if provider == "openai":
            llm_provider = OpenAIProvider(model="gpt-4o-mini")  # Fast and cheap
        elif provider == "anthropic":
            llm_provider = AnthropicProvider(model="claude-3-haiku-20240307")  # Fast Claude
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        response = llm_provider.call(evaluation_prompt, max_tokens=200, temperature=0.1)

        # Parse JSON response
        result_text = response.content.strip()

        # Remove markdown code blocks if present
        if result_text.startswith("```"):
            result_text = result_text.split("\n", 1)[1]
        if result_text.endswith("```"):
            result_text = result_text.rsplit("\n", 1)[0]

        result = json.loads(result_text)

        # Validate and clean the results
        expected_keys = ['factual_accuracy', 'coherence', 'relevance', 'conciseness', 'readability']
        cleaned_result = {}

        for key in expected_keys:
            value = result.get(key, 0.0)
            # Ensure value is between 0 and 1
            cleaned_result[f'llm_{key}'] = max(0.0, min(1.0, float(value)))

        return cleaned_result

    except Exception as e:
        print(f"LLM evaluation failed: {e}")
        # Return neutral scores on failure
        return {
            'llm_factual_accuracy': 0.5,
            'llm_coherence': 0.5,
            'llm_relevance': 0.5,
            'llm_conciseness': 0.5,
            'llm_readability': 0.5
        }


def extract_named_entities_placeholder(text: str) -> List[str]:
    """Placeholder for proper NER - currently uses regex"""
    entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
    return list(set(entities))


def calculate_length_compliance(summary: str, max_chars: int = 1200) -> float:
    """Check if summary meets length requirements"""
    if len(summary) <= max_chars:
        return 1.0
    else:
        return max_chars / len(summary)


def calculate_entity_preservation(source_text: str, summary: str) -> float:
    """Calculate factual accuracy proxy through entity preservation"""
    source_entities = extract_named_entities_placeholder(source_text)
    summary_entities = extract_named_entities_placeholder(summary)

    if not source_entities:
        return 1.0

    entity_overlap = len(set(source_entities) & set(summary_entities))
    return entity_overlap / len(source_entities)


def calculate_semantic_similarity(source_text: str, summary: str) -> float:
    """Simple word overlap similarity"""
    try:
        source_words = set(w.lower().strip() for w in source_text.split() if len(w) > 2)
        summary_words = set(w.lower().strip() for w in summary.split() if len(w) > 2)

        if not source_words:
            return 0.0

        intersection = len(source_words & summary_words)
        union = len(source_words | summary_words)

        if union == 0:
            return 0.0

        return intersection / union

    except Exception as e:
        print(f"Semantic similarity failed: {e}")
        return 0.0


def calculate_semantic_uniqueness(summary: str, threshold: float = 0.8) -> float:
    """Calculate semantic uniqueness of sentences in summary"""
    try:
        sentences = [s.strip() for s in summary.split('.') if s.strip()]

        if len(sentences) <= 1:
            return 1.0

        unique_sentences = []
        for sentence in sentences:
            is_unique = True
            sentence_words = set(sentence.lower().split())

            for unique_sentence in unique_sentences:
                unique_words = set(unique_sentence.lower().split())

                if len(sentence_words) > 0 and len(unique_words) > 0:
                    intersection = len(sentence_words & unique_words)
                    union = len(sentence_words | unique_words)
                    similarity = intersection / union if union > 0 else 0

                    if similarity > threshold:
                        is_unique = False
                        break

            if is_unique:
                unique_sentences.append(sentence)

        return len(unique_sentences) / len(sentences)

    except Exception as e:
        print(f"Semantic uniqueness calculation failed: {e}")
        sentences = [s.strip() for s in summary.split('.') if s.strip()]
        if len(sentences) <= 1:
            return 1.0
        unique_sentences = len(set(s.lower() for s in sentences))
        return unique_sentences / len(sentences)


def calculate_quality_metrics(source_text: str, summary: str, fast_mode=False, llm_provider="openai") -> Dict[
    str, float]:
    """Calculate quality metrics with optional LLM evaluation"""

    # Basic metrics (always calculated)
    metrics = {
        'length_compliance': calculate_length_compliance(summary),
        'entity_preservation': calculate_entity_preservation(source_text, summary),
        'semantic_similarity': calculate_semantic_similarity(source_text, summary),
        'semantic_uniqueness': calculate_semantic_uniqueness(summary)
    }

    if not fast_mode:
        # Add LLM-based evaluation (single call, multiple dimensions)
        llm_metrics = evaluate_with_llm(source_text, summary, llm_provider)
        metrics.update(llm_metrics)

    return metrics


def calculate_composite_quality_score(quality_metrics: Dict[str, float]) -> float:
    """Calculate weighted composite quality score"""

    # Check if we have LLM metrics
    has_llm_metrics = any(key.startswith('llm_') for key in quality_metrics.keys())

    if has_llm_metrics:
        # Use LLM metrics heavily (they're more comprehensive)
        weights = {
            # LLM metrics (70% total weight)
            'llm_factual_accuracy': 0.25,  # Most important
            'llm_coherence': 0.15,  # Structure matters
            'llm_relevance': 0.15,  # Content selection
            'llm_conciseness': 0.10,  # Brevity
            'llm_readability': 0.05,  # Clarity

            # Basic metrics (30% total weight)
            'semantic_similarity': 0.10,  # Word overlap
            'entity_preservation': 0.10,  # Factual proxy
            'semantic_uniqueness': 0.05,  # Anti-repetition
            'length_compliance': 0.05,  # Length requirements
        }
    else:
        # Fallback weights without LLM metrics
        weights = {
            'semantic_similarity': 0.30,
            'entity_preservation': 0.25,
            'semantic_uniqueness': 0.25,
            'length_compliance': 0.20,
        }

    # Calculate weighted score
    composite_score = sum(
        weights.get(metric, 0) * value
        for metric, value in quality_metrics.items()
        if metric in weights and value is not None
    )

    return min(1.0, max(0.0, composite_score))


# Example usage
if __name__ == "__main__":
    source_text = """
    Artificial intelligence (AI) refers to the simulation of human intelligence in machines 
    that are programmed to think like humans and mimic their actions. The term may also be 
    applied to any machine that exhibits traits associated with a human mind such as learning 
    and problem-solving. AI has become increasingly important in modern technology.
    """

    summary = "AI simulates human intelligence in machines for learning and problem-solving in modern technology."

    # Test the new evaluation
    print("Testing new LLM-based evaluation...")
    metrics = calculate_quality_metrics(source_text, summary, fast_mode=False, llm_provider="openai")
    composite_score = calculate_composite_quality_score(metrics)

    print("Quality Metrics:")
    for metric, score in metrics.items():
        print(f"  {metric}: {score:.3f}")

    print(f"\nComposite Score: {composite_score:.3f}")

if __name__ == "__main__":
    print("=" * 60)
    print("TESTING LLM-BASED QUALITY EVALUATION")
    print("=" * 60)

    # Test cases with different quality levels
    test_cases = [
        {
            "name": "High Quality Summary",
            "source": """
           Climate change refers to long-term shifts in global temperatures and weather patterns. 
           While climate variations are natural, since the 1800s human activities have been the main 
           driver of climate change, primarily due to the burning of fossil fuels like coal, oil and gas. 
           Burning fossil fuels generates greenhouse gas emissions that act like a blanket wrapped around 
           the Earth, trapping the sun's heat and raising temperatures. The main greenhouse gases that are 
           causing climate change include carbon dioxide and methane. These come from using gasoline for 
           driving a car or coal for heating a building, for example. Clearing land and cutting down forests 
           can also release carbon dioxide. Agriculture and oil and gas operations are major sources of methane emissions.
           """,
            "summary": "Climate change involves long-term shifts in global temperatures primarily driven by human activities since the 1800s. Burning fossil fuels like coal, oil, and gas generates greenhouse gas emissions that trap heat around Earth. The main greenhouse gases causing this are carbon dioxide and methane, released through activities like driving cars, heating buildings, deforestation, agriculture, and oil/gas operations."
        },
        {
            "name": "Medium Quality Summary",
            "source": """
           Machine learning is a subset of artificial intelligence that enables computers to learn and improve 
           from experience without being explicitly programmed. It focuses on developing algorithms that can 
           access data and use it to learn for themselves. The process begins with observations or data, such as 
           examples, direct experience, or instruction, in order to look for patterns and make better decisions 
           in the future based on the examples provided. The primary aim is to allow computers to learn automatically 
           without human intervention and adjust actions accordingly.
           """,
            "summary": "Machine learning is part of AI where computers learn from data automatically. It uses algorithms to find patterns and make decisions without being programmed for each task."
        },
        {
            "name": "Low Quality Summary (with errors)",
            "source": """
           The Great Wall of China is a series of fortifications built across the northern borders of ancient Chinese 
           states and Imperial China as protection against raids and invasions. The wall was built over many centuries 
           by different dynasties, with the most famous sections built by the Ming Dynasty between 1368 and 1644. 
           Contrary to popular belief, the Great Wall is not visible from space with the naked eye. The wall stretches 
           approximately 13,000 miles and includes walls, trenches, and natural barriers.
           """,
            "summary": "The Great Wall of China was built in one year by the Ming Dynasty and is clearly visible from space. It is only 1,000 miles long and was built to keep out dinosaurs."
        }
    ]

    print("\nTesting both OpenAI and Anthropic providers...\n")

    for i, test_case in enumerate(test_cases, 1):
        print(f"TEST CASE {i}: {test_case['name']}")
        print("-" * 50)
        print(f"Source length: {len(test_case['source'])} chars")
        print(f"Summary length: {len(test_case['summary'])} chars")
        print()

        # Test with both providers
        for provider in ["openai", "anthropic"]:
            print(f"🔄 Testing with {provider.upper()}...")

            try:
                # Calculate metrics
                metrics = calculate_quality_metrics(
                    test_case['source'],
                    test_case['summary'],
                    fast_mode=False,
                    llm_provider=provider
                )

                composite_score = calculate_composite_quality_score(metrics)

                print(f"✅ {provider.upper()} Results:")
                print(f"   Composite Score: {composite_score:.3f}")

                # Show LLM-specific metrics
                llm_metrics = {k: v for k, v in metrics.items() if k.startswith('llm_')}
                if llm_metrics:
                    print("   LLM Evaluation Breakdown:")
                    for metric, score in llm_metrics.items():
                        clean_name = metric.replace('llm_', '').replace('_', ' ').title()
                        print(f"     {clean_name}: {score:.3f}")

                # Show basic metrics
                basic_metrics = {k: v for k, v in metrics.items() if not k.startswith('llm_')}
                print("   Basic Metrics:")
                for metric, score in basic_metrics.items():
                    clean_name = metric.replace('_', ' ').title()
                    print(f"     {clean_name}: {score:.3f}")

            except Exception as e:
                print(f"❌ {provider.upper()} failed: {e}")

            print()

        print("=" * 60)
        print()

    # Speed comparison test
    print("SPEED COMPARISON TEST")
    print("-" * 30)

    import time

    test_text = test_cases[1]['source']  # Medium case
    test_summary = test_cases[1]['summary']

    # Test fast mode
    print("Testing fast_mode=True...")
    start_time = time.time()
    fast_metrics = calculate_quality_metrics(test_text, test_summary, fast_mode=True)
    fast_time = time.time() - start_time
    fast_score = calculate_composite_quality_score(fast_metrics)

    print(f"⚡ Fast mode: {fast_time:.2f}s, Score: {fast_score:.3f}")

    # Test full mode
    print("Testing fast_mode=False with LLM evaluation...")
    start_time = time.time()
    full_metrics = calculate_quality_metrics(test_text, test_summary, fast_mode=False, llm_provider="openai")
    full_time = time.time() - start_time
    full_score = calculate_composite_quality_score(full_metrics)

    print(f"🎯 Full mode: {full_time:.2f}s, Score: {full_score:.3f}")
    print(f"📊 Speed difference: {full_time / fast_time:.1f}x slower for full evaluation")

    print("\n" + "=" * 60)
    print("✅ ALL TESTS COMPLETED")
    print("=" * 60)