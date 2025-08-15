import anthropic
from .base_provider import BaseLLMProvider, LLMResponse, UsageInfo, Message
from typing import Dict, Union, List


class AnthropicProvider(BaseLLMProvider):
    def __init__(self, model: str = "claude-3-haiku-20240307"):
        super().__init__(model)
        self.client = anthropic.Anthropic()

    def call(self, messages: Union[str, List[Message]], max_tokens: int = 100,
             temperature: float = 0.3) -> LLMResponse:
        """Support both single prompts and full conversations"""

        # Convert to proper format
        message_list = self._prepare_messages(messages)

        # Convert to Anthropic format
        anthropic_messages = []
        system_content = None

        for msg in message_list:
            if msg.role == "system":
                system_content = msg.content
            else:
                anthropic_messages.append({
                    "role": msg.role,
                    "content": msg.content
                })

        # Build request parameters
        request_params = {
            "model": self.model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature
        }

        if system_content:
            request_params["system"] = system_content

        response = self.client.messages.create(**request_params)

        # Calculate actual cost
        pricing = self.get_current_pricing()
        input_cost = response.usage.input_tokens * pricing['input'] / 1_000_000
        output_cost = response.usage.output_tokens * pricing['output'] / 1_000_000
        total_cost = input_cost + output_cost

        # Create usage info
        usage = UsageInfo(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            cost_usd=total_cost
        )

        # Update tracking
        self.total_cost += total_cost
        self.total_calls += 1

        return LLMResponse(
            content=response.content[0].text.strip(),
            usage=usage,
            raw_response=response
        )

    def get_current_pricing(self) -> Dict[str, float]:
        """Get current Anthropic pricing (USD per 1m tokens) - Updated August 2025"""

        pricing_map = {
            # Claude 4 Series (Current - January 2025)
            "claude-sonnet-4-20250514": {"input": 3.0, "output": 15.0},
            "claude-opus-4": {"input": 15.0, "output": 75.0},
            "claude-opus-4.1": {"input": 15.0, "output": 75.0},

            # Claude 3.5 Series
            "claude-3-5-sonnet-20241022": {"input": 3.0, "output": 15.0},
            "claude-3-5-sonnet-20240620": {"input": 3.0, "output": 15.0},
            "claude-3-5-haiku-20241022": {"input": 0.8, "output": 4.0},

            # Claude 3 Series
            "claude-3-opus-20240229": {"input": 15.0, "output": 75.0},
            "claude-3-sonnet-20240229": {"input": 3.0, "output": 15.0},
            "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
        }

        if self.model not in pricing_map:
            raise ValueError(f"Unknown model pricing for {self.model}. Available models: {list(pricing_map.keys())}")

        return pricing_map[self.model]