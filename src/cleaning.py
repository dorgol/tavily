import trafilatura
import re

def clean_content(text: str) -> str:
    """
    Simple content cleaning with trafilatura fallback to basic regex cleaning
    """
    # Try trafilatura first (if we have HTML-like content)
    if '<' in text and '>' in text:
        try:
            cleaned = trafilatura.extract(text,
                                          favor_precision=True,
                                          include_links=False,
                                          include_images=False)
            if cleaned and len(cleaned.strip()) > 50:
                return cleaned.strip()
        except:
            pass

    # Fallback to basic regex cleaning
    return basic_clean(text)


def basic_clean(text: str) -> str:
    """Basic regex-based cleaning for markdown/text content"""

    # Remove image references
    text = re.sub(r'!\[Image \d+\].*?\)', '', text)
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)

    # Remove standalone links (but keep linked text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

    # Remove navigation patterns (bullet points with just links/navigation)
    text = re.sub(r'^\s*[\*\-\+]\s*[A-Z][^.!?]*$', '', text, flags=re.MULTILINE)

    # Remove repeated whitespace and clean up
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)

    # Remove common web artifacts
    artifacts = [
        'Skip to main content',
        'Search Search or ask a question',
        'Sign in',
        'Cart 0 items',
        'Provide feedback',
        'Follow us'
    ]

    for artifact in artifacts:
        text = text.replace(artifact, '')

    return text.strip()
