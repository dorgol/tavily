from ..summarization_strategies import (
    tfidf_extractive,
    textrank_extractive,
    bart_abstractive,
    t5_abstractive,
    gpt_abstractive,
    claude_abstractive,
    hybrid_extractive_polish
)

STRATEGIES = {
    'tfidf_extractive': tfidf_extractive,
    'textrank_extractive': textrank_extractive,
    'bart_abstractive': bart_abstractive,
    't5_abstractive': t5_abstractive,
    'gpt_abstractive': gpt_abstractive,
    'claude_abstractive': claude_abstractive,
    'hybrid_polish': hybrid_extractive_polish,
}