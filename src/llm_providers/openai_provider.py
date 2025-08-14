import openai
from .base_provider import BaseLLMProvider, LLMResponse, UsageInfo, Message
from typing import Dict, Union, List


class OpenAIProvider(BaseLLMProvider):
    def __init__(self, model: str = "gpt-3.5-turbo"):
        super().__init__(model)

    def call(self, messages: Union[str, List[Message]], max_tokens: int = 100,
             temperature: float = 0.3) -> LLMResponse:
        """Support both single prompts and full conversations"""

        # Convert to proper format
        message_list = self._prepare_messages(messages)

        # Convert to OpenAI format
        openai_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in message_list
        ]

        response = openai.chat.completions.create(
            model=self.model,
            messages=openai_messages,
            max_tokens=max_tokens,
            temperature=temperature
        )

        # Calculate actual cost
        pricing = self.get_current_pricing()
        input_cost = response.usage.prompt_tokens * pricing['input'] / 1_000_000
        output_cost = response.usage.completion_tokens * pricing['output'] / 1_000_000
        total_cost = input_cost + output_cost

        # Create usage info
        usage = UsageInfo(
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
            cost_usd=total_cost
        )

        # Update tracking
        self.total_cost += total_cost
        self.total_calls += 1

        return LLMResponse(
            content=response.choices[0].message.content.strip(),
            usage=usage,
            raw_response=response
        )

    def get_current_pricing(self) -> Dict[str, float]:
        """Get current OpenAI pricing (USD per 1m tokens) - Updated August 2025"""

        pricing_map = {
            # GPT-5 Series (Latest - January 2025)
            "gpt-5": {"input": 1.25, "output": 10.0},
            "gpt-5-mini": {"input": 0.5, "output": 2.0},
            "gpt-5-nano": {"input": 0.2, "output": 0.8},

            # GPT-4 Series
            "gpt-4o": {"input": 2.5, "output": 10.0},
            "gpt-4o-mini": {"input": 0.15, "output": 0.6},
            "gpt-4-turbo": {"input": 10.0, "output": 30.0},
            "gpt-4": {"input": 30.0, "output": 60.0},

            # GPT-3.5 Series
            "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
            "gpt-3.5-turbo-0125": {"input": 0.5, "output": 1.5},

            # o-series (Reasoning Models)
            "o1": {"input": 15.0, "output": 60.0},
            "o1-mini": {"input": 3.0, "output": 12.0},
            "o3-mini": {"input": 1.0, "output": 4.0},
            "o4-mini": {"input": 0.5, "output": 2.0},
        }

        if self.model not in pricing_map:
            raise ValueError(f"Unknown model pricing for {self.model}. Available models: {list(pricing_map.keys())}")

        return pricing_map[self.model]