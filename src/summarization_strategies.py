import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline
import nltk
from nltk.tokenize import sent_tokenize
from llm_providers.openai_provider import OpenAIProvider
from llm_providers.anthropic_provider import AnthropicProvider
from llm_providers.base_provider import LLMResponse, UsageInfo
import time
from typing import Tuple

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


def _create_local_response(summary: str) -> LLMResponse:
    """Create mock LLMResponse for local strategies with zero cost"""
    usage = UsageInfo(
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        cost_usd=0.0
    )

    return LLMResponse(
        content=summary,
        usage=usage,
        raw_response=None
    )


def tfidf_extractive(text: str) -> LLMResponse:
    """Fast extractive summarization using TF-IDF"""
    sentences = sent_tokenize(text)

    if len(sentences) <= 2:
        return _create_local_response(text)

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
    tfidf_matrix = vectorizer.fit_transform(sentences)
    sentence_scores = np.array(tfidf_matrix.sum(axis=1)).flatten()

    # Select top sentences (max 3-4 for conciseness)
    n_sentences = min(3, len(sentences))
    top_indices = sentence_scores.argsort()[-n_sentences:]
    top_indices.sort()  # Maintain original order

    summary = ' '.join([sentences[i] for i in top_indices])

    return _create_local_response(summary)


def textrank_extractive(text: str) -> LLMResponse:
    """TextRank algorithm for extractive summarization"""
    from sklearn.metrics.pairwise import cosine_similarity

    sentences = sent_tokenize(text)

    if len(sentences) <= 2:
        return _create_local_response(text)

    # Simple word-based similarity
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(sentences)

    # Similarity matrix
    similarity_matrix = cosine_similarity(tfidf_matrix)

    # PageRank-style scoring
    scores = np.ones(len(sentences))
    for _ in range(10):  # Simple iteration
        new_scores = np.zeros(len(sentences))
        for i in range(len(sentences)):
            for j in range(len(sentences)):
                if i != j:
                    new_scores[i] += similarity_matrix[i][j] * scores[j]
        scores = new_scores / (np.sum(new_scores) + 1e-8)

    # Select top sentences
    n_sentences = min(3, len(sentences))
    top_indices = scores.argsort()[-n_sentences:]
    top_indices.sort()

    summary = ' '.join([sentences[i] for i in top_indices])

    return _create_local_response(summary)


def bart_abstractive(text: str) -> LLMResponse:
    """BART model for abstractive summarization"""
    summarizer = pipeline("summarization",
                          model="facebook/bart-large-cnn",
                          tokenizer="facebook/bart-large-cnn")

    # Chunk text if too long (BART limit ~1024 tokens)
    max_input_length = 1000  # Conservative estimate
    if len(text) > max_input_length:
        text = text[:max_input_length]

    result = summarizer(text,
                        min_length=30,
                        do_sample=False)

    summary = result[0]['summary_text']

    return _create_local_response(summary)


def t5_abstractive(text: str) -> LLMResponse:
    """T5-small model for abstractive summarization"""
    summarizer = pipeline("summarization",
                          model="t5-small",
                          tokenizer="t5-small")

    # T5 needs "summarize: " prefix
    input_text = f"summarize: {text}"

    result = summarizer(input_text,
                        min_length=30,
                        do_sample=False)

    summary = result[0]['summary_text']

    return _create_local_response(summary)


def gpt_abstractive(text: str, max_chars: int = 1200) -> LLMResponse:
    """GPT abstractive summarization"""

    prompt = f"""
    Summarize the following text in a clear, concise way. 
    Keep the summary under {max_chars} characters.
    Focus on the most important information.

    Text: {text}

    Summary:
    """

    provider = OpenAIProvider()
    response = provider.call(prompt, max_tokens=300, temperature=0.3)

    return response


def claude_abstractive(text: str, max_chars: int = 1200) -> LLMResponse:
    """Claude abstractive summarization"""

    prompt = f"""
    Summarize the following text in a clear, concise way. 
    Keep the summary under {max_chars} characters.
    Focus on the most important information.

    Text: {text}

    Summary:
    """

    provider = AnthropicProvider()
    response = provider.call(prompt, max_tokens=300, temperature=0.3)

    return response


def hybrid_extractive_polish(text: str, max_chars: int = 1200) -> LLMResponse:
    """Hybrid: Extract key sentences, then polish with LLM"""

    # Step 1: Extract key sentences with TF-IDF
    key_sentences_response = tfidf_extractive(text)
    key_sentences = key_sentences_response.content

    # Step 2: Polish with LLM
    prompt = f"""
    Improve this summary by making it more coherent and concise.
    Keep it under {max_chars} characters.

    Draft summary: {key_sentences}

    Improved summary:
    """

    provider = OpenAIProvider()
    response = provider.call(prompt, max_tokens=200, temperature=0.3)

    return response


# Strategy registry for easy testing
STRATEGIES = {
    'tfidf_extractive': tfidf_extractive,
    'textrank_extractive': textrank_extractive,
    'bart_abstractive': bart_abstractive,
    't5_abstractive': t5_abstractive,
    'gpt_abstractive': gpt_abstractive,
    'claude_abstractive': claude_abstractive,
    'hybrid_polish': hybrid_extractive_polish,
}


def test_strategy(strategy_name: str, text: str, max_chars: int = 1200) -> Tuple[str, float]:
    """Test a strategy and return (summary, time_taken)"""

    if strategy_name not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    start_time = time.time()
    response = STRATEGIES[strategy_name](text, max_chars)
    end_time = time.time()

    return response.content, (end_time - start_time)
