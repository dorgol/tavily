from typing import Dict, List
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Optional libraries with graceful fallback
try:
    from deepeval.metrics import SummarizationMetric, GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    DEEPEVAL_AVAILABLE = True
except ImportError:
    DEEPEVAL_AVAILABLE = False
    print("DeepEval not available. Using basic metrics only.")

try:
    from rouge_score import rouge_scorer

    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("rouge-score not available. Using simple word overlap instead.")


def extract_named_entities_placeholder(text: str) -> List[str]:
    """Placeholder for proper NER - currently uses regex"""
    # TODO: Replace with spaCy NER for better entity extraction
    entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
    return list(set(entities))


def calculate_length_compliance(summary: str, max_chars: int = 1200) -> float:
    """Check if summary meets length requirements (now measures real compliance)"""
    if len(summary) <= max_chars:
        return 1.0
    else:
        # Penalize over-length summaries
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
    """Calculate semantic similarity between source and summary"""
    try:
        model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
        source_emb = model.encode([source_text[:1000]])  # Limit for efficiency
        summary_emb = model.encode([summary])

        similarity = cosine_similarity(source_emb, summary_emb)[0][0]
        return float(similarity)
    except Exception as e:
        print(f"Semantic similarity calculation failed: {e}")
        return 0.0


def calculate_rouge_scores(summary: str, baseline_summary: str) -> Dict[str, float]:
    """Calculate ROUGE scores (L, 1, 2) if rouge-score library available"""
    if not ROUGE_AVAILABLE or not baseline_summary:
        return {}

    try:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(baseline_summary, summary)

        return {
            'rouge_1': scores['rouge1'].fmeasure,
            'rouge_2': scores['rouge2'].fmeasure,
            'rouge_l': scores['rougeL'].fmeasure
        }
    except Exception as e:
        print(f"ROUGE calculation failed: {e}")
        return {}


def calculate_baseline_overlap(summary: str, baseline_summary: str) -> float:
    """Calculate overlap with baseline - uses ROUGE-L if available, otherwise simple word overlap"""
    if not baseline_summary:
        return 0.0

    # Use real ROUGE-L if available
    if ROUGE_AVAILABLE:
        rouge_scores = calculate_rouge_scores(summary, baseline_summary)
        return rouge_scores.get('rouge_l', 0.0)

    # Fallback to simple word overlap
    baseline_words = set(baseline_summary.lower().split())
    summary_words = set(summary.lower().split())

    if not baseline_words:
        return 0.0

    word_overlap = len(baseline_words & summary_words) / len(baseline_words)
    return word_overlap


def calculate_semantic_uniqueness(summary: str, threshold: float = 0.8) -> float:
    """Calculate semantic uniqueness of sentences in summary"""
    sentences = [s.strip() for s in summary.split('.') if s.strip()]

    if len(sentences) <= 1:
        return 1.0

    try:
        # Create sentence embeddings
        model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
        embeddings = model.encode(sentences)

        # Calculate pairwise similarities
        similarities = cosine_similarity(embeddings)

        # Count sentences that are semantically unique
        unique_count = 0
        for i in range(len(sentences)):
            is_unique = True
            for j in range(i):
                if similarities[i][j] > threshold:
                    is_unique = False
                    break
            if is_unique:
                unique_count += 1

        return unique_count / len(sentences)

    except Exception as e:
        print(f"Semantic uniqueness calculation failed: {e}")
        # Fallback to simple text-based uniqueness
        unique_sentences = len(set(s.lower() for s in sentences))
        return unique_sentences / len(sentences)


def calculate_readability_score(text: str) -> float:
    """Simple readability score based on sentence and word length"""
    if not text.strip():
        return 0.0

    sentences = [s for s in text.split('.') if s.strip()]
    words = text.split()

    if len(sentences) == 0 or len(words) == 0:
        return 0.0

    avg_sentence_length = len(words) / len(sentences)
    avg_word_length = sum(len(word) for word in words) / len(words)

    # Simple readability formula (lower complexity = higher readability)
    # Normalize to 0-1 where 1 = very readable
    complexity = (avg_sentence_length / 20) + (avg_word_length / 6)
    readability = 1.0 / (1.0 + complexity)

    return min(1.0, max(0.0, readability))


def calculate_information_density(source_text: str, summary: str) -> float:
    """Measure information preserved per character in summary"""
    if len(summary) == 0:
        return 0.0

    # Simple proxy: unique important words preserved per character
    source_words = set(word.lower() for word in source_text.split()
                       if len(word) > 3 and word.isalpha())  # Filter important words
    summary_words = set(word.lower() for word in summary.split()
                        if len(word) > 3 and word.isalpha())

    if not source_words:
        return 0.0

    preserved_info_ratio = len(source_words & summary_words) / len(source_words)
    density = (preserved_info_ratio / len(summary)) * 1000  # Scale for readability

    return min(1.0, density)


def calculate_deepeval_metrics(source_text: str, summary: str) -> Dict[str, float]:
    """Calculate comprehensive DeepEval metrics if available"""
    if not DEEPEVAL_AVAILABLE:
        return {}

    try:
        # Create test case for DeepEval
        test_case = LLMTestCase(
            input=source_text,
            actual_output=summary
        )

        metrics_results = {}

        # 1. SummarizationMetric (factual consistency + coverage)
        summarization_metric = SummarizationMetric(
            threshold=0.0,  # We just want the score, not pass/fail
            n=5,  # Generate 5 assessment questions for better coverage
            assessment_questions=[
                "Does the summary accurately represent the main points of the source?",
                "Are there any factual errors or contradictions in the summary?",
                "Does the summary include the most important information?",
                "Is the summary free from hallucinated information?",
                "Does the summary maintain the context of the original text?"
            ]
        )
        summarization_metric.measure(test_case)
        metrics_results['deepeval_summarization'] = summarization_metric.score

        # 2. G-Eval for Coherence
        coherence_metric = GEval(
            name="Coherence",
            criteria="Evaluate the logical flow and organization of the summary. The summary should be well-structured with ideas that connect smoothly.",
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.0
        )
        coherence_metric.measure(test_case)
        metrics_results['deepeval_coherence'] = coherence_metric.score

        # 3. G-Eval for Readability
        readability_metric = GEval(
            name="Readability",
            criteria="Evaluate how easy the summary is to read and understand. Consider sentence structure, word choice, and clarity of expression.",
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.0
        )
        readability_metric.measure(test_case)
        metrics_results['deepeval_readability'] = readability_metric.score

        # 4. G-Eval for Information Density
        info_density_metric = GEval(
            name="Information Density",
            criteria="Evaluate how efficiently the summary conveys information. A good summary should pack important details without being verbose or redundant.",
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.0
        )
        info_density_metric.measure(test_case)
        metrics_results['deepeval_info_density'] = info_density_metric.score

        # 5. G-Eval for Relevance
        relevance_metric = GEval(
            name="Relevance",
            criteria="Evaluate whether the summary focuses on the most important and relevant information from the source, avoiding unnecessary details.",
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.0
        )
        relevance_metric.measure(test_case)
        metrics_results['deepeval_relevance'] = relevance_metric.score

        # 6. G-Eval for Conciseness
        conciseness_metric = GEval(
            name="Conciseness",
            criteria="Evaluate whether the summary is appropriately brief while still capturing essential information. Penalize unnecessary wordiness.",
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.0
        )
        conciseness_metric.measure(test_case)
        metrics_results['deepeval_conciseness'] = conciseness_metric.score

        return metrics_results

    except Exception as e:
        print(f"DeepEval metrics calculation failed: {e}")
        return {}


def calculate_quality_metrics(source_text: str, summary: str, baseline_summary: str = "") -> Dict[str, float]:
    """Calculate all quality metrics"""

    # Basic metrics (always available)
    metrics = {
        'length_compliance': calculate_length_compliance(summary),
        'entity_preservation': calculate_entity_preservation(source_text, summary),
        'semantic_similarity': calculate_semantic_similarity(source_text, summary),
        'semantic_uniqueness': calculate_semantic_uniqueness(summary),
        'readability_score': calculate_readability_score(summary),
        'information_density': calculate_information_density(source_text, summary)
    }

    # Baseline overlap (if baseline provided)
    if baseline_summary:
        metrics['baseline_overlap'] = calculate_baseline_overlap(summary, baseline_summary)

        # Add individual ROUGE scores if available
        rouge_scores = calculate_rouge_scores(summary, baseline_summary)
        metrics.update(rouge_scores)

    # DeepEval metrics (if available)
    if DEEPEVAL_AVAILABLE:
        deepeval_metrics = calculate_deepeval_metrics(source_text, summary)
        metrics.update(deepeval_metrics)

    return metrics


def calculate_composite_quality_score(quality_metrics: Dict[str, float]) -> float:
    """Calculate weighted composite quality score"""

    # Define weights based on what's available
    if DEEPEVAL_AVAILABLE and 'deepeval_summarization' in quality_metrics:
        # Use DeepEval extensively for primary evaluation
        weights = {
            # DeepEval metrics (70% total weight)
            'deepeval_summarization': 0.25,  # Factual accuracy + coverage
            'deepeval_coherence': 0.15,  # Logical flow
            'deepeval_readability': 0.10,  # Clarity and ease of reading
            'deepeval_relevance': 0.10,  # Focus on important info
            'deepeval_conciseness': 0.05,  # Appropriate brevity
            'deepeval_info_density': 0.05,  # Information efficiency

            # Basic metrics (25% total weight)
            'semantic_similarity': 0.10,  # Source-summary similarity
            'entity_preservation': 0.08,  # Named entity retention
            'semantic_uniqueness': 0.07,  # Anti-repetition

            # Simple metrics (5% total weight)
            'length_compliance': 0.05,  # Length requirements

            # Optional
            'baseline_overlap': 0.0  # Only if baseline provided
        }
    else:
        # Fallback weights without DeepEval (enhanced basic metrics)
        weights = {
            'semantic_similarity': 0.25,
            'entity_preservation': 0.20,
            'semantic_uniqueness': 0.15,
            'readability_score': 0.15,  # Our basic readability
            'information_density': 0.10,  # Our basic info density
            'length_compliance': 0.10,
            'baseline_overlap': 0.05  # Small weight if available
        }

    # Add baseline overlap weight if it exists and is meaningful
    if 'baseline_overlap' in quality_metrics and quality_metrics['baseline_overlap'] > 0:
        if DEEPEVAL_AVAILABLE:
            weights['baseline_overlap'] = 0.10
            # Reduce other weights proportionally to maintain total = 1.0
            reduction_factor = 0.9 / sum(v for k, v in weights.items() if k != 'baseline_overlap')
            for k in weights:
                if k != 'baseline_overlap':
                    weights[k] *= reduction_factor
        # For non-DeepEval case, baseline_overlap already has weight

    # Calculate weighted score
    composite_score = sum(
        weights.get(metric, 0) * value
        for metric, value in quality_metrics.items()
        if metric in weights and value is not None
    )

    return min(1.0, max(0.0, composite_score))


def get_quality_breakdown_explanation(quality_metrics: Dict[str, float]) -> str:
    """Generate human-readable explanation of quality scores"""

    explanations = []

    # DeepEval metrics explanations
    if DEEPEVAL_AVAILABLE:
        if quality_metrics.get('deepeval_summarization', 0) < 0.7:
            explanations.append(
                f"Low factual accuracy/coverage ({quality_metrics.get('deepeval_summarization', 0):.2f})")

        if quality_metrics.get('deepeval_coherence', 0) < 0.7:
            explanations.append(f"Poor logical flow ({quality_metrics.get('deepeval_coherence', 0):.2f})")

        if quality_metrics.get('deepeval_readability', 0) < 0.7:
            explanations.append(f"Low readability ({quality_metrics.get('deepeval_readability', 0):.2f})")

        if quality_metrics.get('deepeval_relevance', 0) < 0.7:
            explanations.append(f"Low relevance ({quality_metrics.get('deepeval_relevance', 0):.2f})")

    # Basic metrics explanations
    if quality_metrics.get('length_compliance', 0) < 1.0:
        over_by = (1.0 / quality_metrics['length_compliance'] - 1.0) * 100
        explanations.append(f"Summary is {over_by:.0f}% over length limit")

    # Semantic similarity
    sem_sim = quality_metrics.get('semantic_similarity', 0)
    if sem_sim < 0.7:
        explanations.append(f"Low semantic similarity ({sem_sim:.2f}) - may not capture main ideas")

    # Entity preservation
    entity_pres = quality_metrics.get('entity_preservation', 0)
    if entity_pres < 0.8:
        explanations.append(f"Only {entity_pres:.1%} of entities preserved - potential factual issues")

    # Uniqueness
    uniqueness = quality_metrics.get('semantic_uniqueness', 0)
    if uniqueness < 0.8:
        explanations.append(f"Low uniqueness ({uniqueness:.2f}) - summary may be repetitive")

    if not explanations:
        explanations.append("Summary meets quality standards across all metrics")

    return "; ".join(explanations)


# Example usage and testing
if __name__ == "__main__":
    # Test with sample data
    source_text = """
    Artificial intelligence (AI) refers to the simulation of human intelligence in machines 
    that are programmed to think like humans and mimic their actions. The term may also be 
    applied to any machine that exhibits traits associated with a human mind such as learning 
    and problem-solving. AI has become increasingly important in modern technology.
    """

    summary = "AI simulates human intelligence in machines for learning and problem-solving in modern technology."
    baseline = "Artificial intelligence mimics human thinking in machines and is important for technology."

    # Calculate metrics
    metrics = calculate_quality_metrics(source_text, summary, baseline)
    composite_score = calculate_composite_quality_score(metrics)
    explanation = get_quality_breakdown_explanation(metrics)

    print("Quality Metrics:")
    for metric, score in metrics.items():
        print(f"  {metric}: {score:.3f}")

    print(f"\nComposite Score: {composite_score:.3f}")
    print(f"Explanation: {explanation}")