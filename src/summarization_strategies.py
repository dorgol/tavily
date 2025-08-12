import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline
import nltk
from nltk.tokenize import sent_tokenize
from llm_handler import LLMHandler
import time
from typing import Tuple

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


def tfidf_extractive(text: str, max_chars: int = 1200) -> str:
    """Fast extractive summarization using TF-IDF"""
    sentences = sent_tokenize(text)

    if len(sentences) <= 2:
        return text[:max_chars]

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
    tfidf_matrix = vectorizer.fit_transform(sentences)
    sentence_scores = np.array(tfidf_matrix.sum(axis=1)).flatten()

    # Select top sentences (max 3-4 for conciseness)
    n_sentences = min(3, len(sentences))
    top_indices = sentence_scores.argsort()[-n_sentences:]
    top_indices.sort()  # Maintain original order

    summary = ' '.join([sentences[i] for i in top_indices])
    return summary[:max_chars]


def textrank_extractive(text: str, max_chars: int = 1200) -> str:
    """TextRank algorithm for extractive summarization"""
    from sklearn.metrics.pairwise import cosine_similarity

    sentences = sent_tokenize(text)

    if len(sentences) <= 2:
        return text[:max_chars]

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
    return summary[:max_chars]


def bart_abstractive(text: str, max_chars: int = 1200) -> str:
    """BART model for abstractive summarization"""
    summarizer = pipeline("summarization",
                          model="facebook/bart-large-cnn",
                          tokenizer="facebook/bart-large-cnn")

    # Chunk text if too long (BART limit ~1024 tokens)
    max_input_length = 1000  # Conservative estimate
    if len(text) > max_input_length:
        text = text[:max_input_length]

    result = summarizer(text,
                        max_length=min(150, max_chars // 8),  # Rough token estimate
                        min_length=30,
                        do_sample=False)

    summary = result[0]['summary_text']
    return summary[:max_chars]


def t5_abstractive(text: str, max_chars: int = 1200) -> str:
    """T5-small model for abstractive summarization"""
    summarizer = pipeline("summarization",
                          model="t5-small",
                          tokenizer="t5-small")

    # T5 needs "summarize: " prefix
    input_text = f"summarize: {text[:1000]}"

    result = summarizer(input_text,
                        max_length=min(150, max_chars // 8),
                        min_length=30,
                        do_sample=False)

    summary = result[0]['summary_text']
    return summary[:max_chars]


def gpt_abstractive(text: str, max_chars: int = 1200) -> str:
    """GPT abstractive summarization"""

    prompt = f"""
    Summarize the following text in a clear, concise way. 
    Keep the summary under {max_chars} characters.
    Focus on the most important information.

    Text: {text}

    Summary:
    """

    llm = LLMHandler(provider='openai')
    summary = llm.call(prompt, max_tokens=300, temperature=0.3)

    return summary[:max_chars]


def claude_abstractive(text: str, max_chars: int = 1200) -> str:
    """Claude abstractive summarization"""

    prompt = f"""
    Summarize the following text in a clear, concise way. 
    Keep the summary under {max_chars} characters.
    Focus on the most important information.

    Text: {text}

    Summary:
    """

    llm = LLMHandler(provider='anthropic')
    summary = llm.call(prompt, max_tokens=300, temperature=0.3)

    return summary[:max_chars]


def hybrid_extractive_polish(text: str, max_chars: int = 1200) -> str:
    """Hybrid: Extract key sentences, then polish with LLM"""

    # Step 1: Extract key sentences with TF-IDF
    key_sentences = tfidf_extractive(text, max_chars * 2)  # Get more content initially

    # Step 2: Polish with LLM
    prompt = f"""
    Improve this summary by making it more coherent and concise.
    Keep it under {max_chars} characters.

    Draft summary: {key_sentences}

    Improved summary:
    """

    llm = LLMHandler(provider='openai')
    polished = llm.call(prompt, max_tokens=200, temperature=0.3)

    return polished[:max_chars]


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
    summary = STRATEGIES[strategy_name](text, max_chars)
    end_time = time.time()

    return summary, (end_time - start_time)
