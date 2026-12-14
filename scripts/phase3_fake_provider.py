"""Deterministic provider used by controlled tests and evaluation."""
from collections.abc import Callable

from src.document_agent.llm import Generation, Message, ProviderError, Settings


class FakeProvider:
    name = "fake"
    model = "scripted-v1"

    def __init__(self, reply: str | Callable[[list[Message]], str] = '{"answer":""}',
                 *, error: str | None = None):
        self.settings = Settings()
        self.reply = reply
        self.error = error
        self.prompts: list[list[Message]] = []

    def health(self):
        return self.error or "available"

    def generate(self, messages, schema):
        self.prompts.append(messages)
        if self.error:
            raise ProviderError(self.error)
        return Generation(self.reply(messages) if callable(self.reply) else self.reply)
