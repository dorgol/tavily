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
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')
    nltk.download('punkt')

# Add after imports, before the nltk section
_MODEL_CACHE = {}

def get_cached_model(model_name: str, task: str = "summarization"):
    """Cache models to avoid reloading"""
    cache_key = f"{task}_{model_name}"
    if cache_key not in _MODEL_CACHE:
        print(f"🔄 Loading {model_name} (first time)")
        _MODEL_CACHE[cache_key] = pipeline(task, model=model_name, tokenizer=model_name)
    return _MODEL_CACHE[cache_key]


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
    summarizer = get_cached_model("facebook/bart-large-cnn")

    # Chunk text if too long (BART limit ~1024 tokens)
    max_input_length = 1000  # Conservative estimate
    if len(text) > max_input_length:
        text = text[:max_input_length]

    result = summarizer(text,
                        do_sample=False)

    summary = result[0]['summary_text']

    return _create_local_response(summary)


def t5_abstractive(text: str) -> LLMResponse:
    """T5-small model for abstractive summarization"""
    summarizer = get_cached_model("t5-small")

    # T5 needs "summarize: " prefix
    input_text = f"summarize: {text}"

    result = summarizer(input_text,
                        do_sample=False)

    summary = result[0]['summary_text']

    return _create_local_response(summary)


def gpt_abstractive(text: str, model: str = "gpt-3.5-turbo", prompt: str = None) -> LLMResponse:
    """GPT abstractive summarization with configurable model and prompt"""

    # Default prompt if none provided
    if prompt is None:
        prompt = """
        Summarize the following text in a clear, concise way. 
        Keep the summary under 1200 characters.
        Focus on the most important information.

        Text: {text}

        Summary:
        """

    # Format prompt with text
    formatted_prompt = prompt.format(text=text)

    provider = OpenAIProvider(model=model)
    response = provider.call(formatted_prompt, max_tokens=300, temperature=0.3)

    return response


def claude_abstractive(text: str, model: str = "claude-3-haiku-20240307", prompt: str = None) -> LLMResponse:
    """Claude abstractive summarization with configurable model and prompt"""

    # Default prompt if none provided
    if prompt is None:
        prompt = """
        Summarize the following text in a clear, concise way. 
        Keep the summary under 1200 characters.
        Focus on the most important information.

        Text: {text}

        Summary:
        """

    # Format prompt with text
    formatted_prompt = prompt.format(text=text)

    provider = AnthropicProvider(model=model)
    response = provider.call(formatted_prompt, max_tokens=300, temperature=0.3)

    return response


def hybrid_extractive_polish(text: str, model: str = "gpt-3.5-turbo", prompt: str = None) -> LLMResponse:
    """Hybrid: Extract key sentences, then polish with LLM - configurable model and prompt"""

    # Step 1: Extract key sentences with TF-IDF
    key_sentences_response = tfidf_extractive(text)
    key_sentences = key_sentences_response.content

    # Step 2: Polish with LLM using configurable model and prompt
    if prompt is None:
        prompt = """
        Improve this summary by making it more coherent and concise.
        Keep it under 1200 characters.

        Draft summary: {draft}

        Improved summary:
        """

    # Format prompt with draft summary
    formatted_prompt = prompt.format(draft=key_sentences)

    provider = OpenAIProvider(model=model)
    response = provider.call(formatted_prompt, max_tokens=200, temperature=0.3)

    return response

def baseline_strategy(text: str, baseline_summary: str) -> LLMResponse:
    """Evaluate the provided baseline summary as a strategy"""
    usage = UsageInfo(input_tokens=0, output_tokens=0, total_tokens=0, cost_usd=0.0)
    return LLMResponse(content=baseline_summary, usage=usage, raw_response=None)


# Strategy registry for easy testing
STRATEGIES = {
    'tfidf_extractive': tfidf_extractive,
    'textrank_extractive': textrank_extractive,
    'bart_abstractive': bart_abstractive,
    't5_abstractive': t5_abstractive,
    'gpt_abstractive': gpt_abstractive,
    'claude_abstractive': claude_abstractive,
    'hybrid_polish': hybrid_extractive_polish,
    'baseline': baseline_strategy

}


def test_strategy(strategy_name: str, text: str, max_chars: int = 1200) -> Tuple[str, float]:
    """Test a strategy and return (summary, time_taken)"""

    if strategy_name not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    start_time = time.time()
    response = STRATEGIES[strategy_name](text)
    end_time = time.time()

    return response.content, (end_time - start_time)
