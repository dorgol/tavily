import openai
import anthropic
import json
from typing import Dict, Any, Optional


class LLMHandler:
    def __init__(self, provider: str = 'openai'):
        self.provider = provider

        if provider == 'anthropic':
            self.client = anthropic.Anthropic()
        elif provider == 'openai':
            pass  # openai uses global client
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def call(self, prompt: str, max_tokens: int = 100, temperature: float = 0.3,
             response_format: str = 'text') -> str:
        """
        Make LLM API call
        response_format: 'text' or 'json'
        """

        try:
            if self.provider == 'openai':
                response = openai.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                result = response.choices[0].message.content.strip()

            elif self.provider == 'anthropic':
                response = self.client.messages.create(
                    model="claude-3-haiku-20240307",
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=[{"role": "user", "content": prompt}]
                )
                result = response.content[0].text.strip()

            # Parse JSON if requested
            if response_format == 'json':
                try:
                    return json.loads(result)
                except json.JSONDecodeError:
                    return {"error": "json_parse_failed", "raw_response": result}

            return result

        except Exception as e:
            if response_format == 'json':
                return {"error": "api_call_failed", "message": str(e)}
            return f"ERROR: {str(e)}"
