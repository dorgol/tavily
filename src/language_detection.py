import fasttext


def detect_language(text: str) -> str:
    """Simple language detection using FastText"""
    try:
        model = fasttext.load_model('lid.176.bin')
        clean_text = text.replace('\n', ' ').strip()

        if len(clean_text) < 10:
            return 'unknown'

        predictions = model.predict(clean_text)
        language = predictions[0][0].replace('__label__', '')

        return language
    except Exception as e:
        print(f"Language detection failed: {e}")
        return 'unknown'