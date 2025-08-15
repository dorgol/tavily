from langdetect import detect


def detect_language(text: str) -> str:
    """Simple language detection using langdetect"""
    try:
        clean_text = text.replace('\n', ' ').strip()

        if len(clean_text) < 10:
            return 'unknown'

        # Detect language
        language = detect(clean_text)
        return language

    except Exception as e:
        print(f"Language detection failed: {e}")
        return 'unknown'
