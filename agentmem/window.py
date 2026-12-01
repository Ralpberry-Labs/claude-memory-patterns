"""Pattern: sliding-window short-term memory.

Keep system messages plus as many of the most recent messages as fit in a token
budget. Tool results stay attached to the assistant message that requested
them, because most chat APIs reject a tool result whose call was dropped.
"""
from __future__ import annotations

from typing import Callable

from .tokens import count_tokens

Message = dict


def _msg_tokens(msg: Message, counter: Callable[[str], int]) -> int:
    return counter(str(msg.get("content", ""))) + 4  # small per-message overhead


class SlidingWindow:
    def __init__(self, max_tokens: int, counter: Callable[[str], int] = count_tokens):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.counter = counter
        self.messages: list[Message] = []

    def add(self, role: str, content: str, **extra) -> None:
        self.messages.append({"role": role, "content": content, **extra})

    def _groups(self, messages: list[Message]) -> list[list[Message]]:
        """Group each assistant message with the tool messages that follow it."""
        groups: list[list[Message]] = []
        for msg in messages:
            if msg["role"] == "tool" and groups and groups[-1][0]["role"] == "assistant":
                groups[-1].append(msg)
            else:
                groups.append([msg])
        return groups

    def view(self) -> list[Message]:
        """Return the messages that fit, oldest first."""
        system = [m for m in self.messages if m["role"] == "system"]
        rest = [m for m in self.messages if m["role"] != "system"]
        budget = self.max_tokens - sum(_msg_tokens(m, self.counter) for m in system)
        kept: list[list[Message]] = []
        for group in reversed(self._groups(rest)):
            cost = sum(_msg_tokens(m, self.counter) for m in group)
            if cost > budget:
                break
            kept.append(group)
            budget -= cost
        return system + [m for group in reversed(kept) for m in group]

    def dropped(self) -> list[Message]:
        """Messages that no longer fit (useful input for a summarizer)."""
        visible = {id(m) for m in self.view()}
        return [m for m in self.messages if id(m) not in visible]
