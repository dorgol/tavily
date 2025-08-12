from abc import ABC, abstractmethod
from typing import Any, List, Union
from dataclasses import dataclass


@dataclass
class Message:
    role: str
    content: str


@dataclass
class UsageInfo:
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float


@dataclass
class LLMResponse:
    content: str
    usage: UsageInfo
    raw_response: Any


class BaseLLMProvider(ABC):
    def __init__(self, model: str):
        self.model = model
        self.total_cost = 0.0
        self.total_calls = 0

    @abstractmethod
    def call(self, messages: Union[str, List[Message]], max_tokens: int = 100,
             temperature: float = 0.3) -> LLMResponse:
        """
        Make API call with either:
        - Single string prompt (converted to user message)
        - List of Message objects for full conversation
        """
        pass

    @staticmethod
    def _prepare_messages(messages: Union[str, List[Message]]) -> List[Message]:
        """Convert string to message format if needed"""
        if isinstance(messages, str):
            return [Message(role="user", content=messages)]
        return messages
