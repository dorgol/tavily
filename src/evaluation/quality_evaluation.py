from typing import Dict, List
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re


def extract_named_entities(text: str) -> List[str]:
    """Simple named entity extraction using capitalization patterns"""
    entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
    return list(set(entities))


def calculate_length_compliance(summary: str, max_chars: int = 1200) -> float:
    """Check if summary meets length requirements"""
    return 1.0 if len(summary) <= max_chars else max_chars / len(summary)


def calculate_entity_preservation(source_text: str, summary: str) -> float:
    """Calculate factual accuracy proxy through entity preservation"""
    source_entities = extract_named_entities(source_text)
    summary_entities = extract_named_entities(summary)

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


def calculate_baseline_overlap(summary: str, baseline_summary: str) -> float:
    """Calculate word overlap with baseline summary (ROUGE-L style)"""
    baseline_words = set(baseline_summary.lower().split())
    summary_words = set(summary.lower().split())

    if not baseline_words:
        return 0.0

    word_overlap = len(baseline_words & summary_words) / len(baseline_words)
    return word_overlap


def calculate_uniqueness_ratio(summary: str) -> float:
    """Calculate anti-repetition measure"""
    sentences = [s.strip() for s in summary.split('.') if s.strip()]

    if not sentences:
        return 1.0

    unique_sentences = len(set(s.lower() for s in sentences))
    return unique_sentences / len(sentences)


def calculate_quality_metrics(source_text: str, summary: str, baseline_summary: str) -> Dict[str, float]:
    """Calculate all quality metrics"""

    return {
        'length_compliance': calculate_length_compliance(summary),
        'entity_preservation': calculate_entity_preservation(source_text, summary),
        'semantic_similarity': calculate_semantic_similarity(source_text, summary),
        'baseline_overlap': calculate_baseline_overlap(summary, baseline_summary),
        'uniqueness_ratio': calculate_uniqueness_ratio(summary)
    }


def calculate_composite_quality_score(quality_metrics: Dict[str, float]) -> float:
    """Calculate weighted composite quality score"""

    weights = {
        'semantic_similarity': 0.3,
        'entity_preservation': 0.25,
        'baseline_overlap': 0.2,
        'uniqueness_ratio': 0.15,
        'length_compliance': 0.1
    }

    composite_score = sum(
        weights[metric] * value
        for metric, value in quality_metrics.items()
        if metric in weights
    )

    return composite_score
