"""Offline demo: one simulated user across two sessions, using several memory tiers.

Run from the repository root:
    python3 examples/demo.py
No API key needed; replace `fake_llm` with a real model call in your app.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentmem import (  # noqa: E402
    EpisodeLog, FactStore, MemoryStore, RollingSummary, Section, build_context, extract_explicit, redact,
)


def fake_llm(prompt: str) -> str:
    return f"(model would answer here, prompt was {len(prompt)} chars)"


def handle_turn(user_text, *, facts, store, convo):
    # 1. Write path: redact, then extract explicit memories.
    clean = redact(user_text)
    for key, value in extract_explicit(clean):
        if key in ("name", "location", "timezone"):
            facts.set("user", key, value, source="explicit")
        else:
            store.add(f"{key}: {value}", kind=key, importance=0.8, source="explicit")
    convo.add("user", clean)

    # 2. Read path: assemble context from the tiers.
    context = build_context([
        Section("Instructions", ["You are a helpful coding assistant."], priority=10),
        Section("About the user", facts.items("user"), priority=8),
        Section("Relevant memories", [m.content for m in store.search(clean, k=5)], priority=5, max_tokens=200),
    ], budget=600)
    messages = [{"role": "system", "content": context}] + convo.messages()
    reply = fake_llm(str(messages))
    convo.add("assistant", reply)
    return context


def main():
    with tempfile.TemporaryDirectory() as tmp:
        facts = FactStore(Path(tmp) / "facts.json")
        store = MemoryStore(str(Path(tmp) / "memory.db"))
        episodes = EpisodeLog(Path(tmp) / "episodes.jsonl")

        print("=== Session 1 ===")
        convo = RollingSummary(max_tokens=300)
        handle_turn("Hi, my name is Dana. I prefer pytest over unittest.", facts=facts, store=store, convo=convo)
        handle_turn("Remember that the staging database is read-only.", facts=facts, store=store, convo=convo)
        handle_turn("My API key is sk-abcdefghijklmnopqrstuvwxyz, please don't store it.",
                    facts=facts, store=store, convo=convo)
        episodes.record("set up test suite", "added pytest config", lessons=["Use pytest fixtures for DB"],
                        success=True)
        store.close()

        print("=== Session 2 (new process, same files) ===")
        facts = FactStore(Path(tmp) / "facts.json")
        store = MemoryStore(str(Path(tmp) / "memory.db"))
        convo = RollingSummary(max_tokens=300)
        context = handle_turn("Can you write tests that touch the staging database?",
                              facts=facts, store=store, convo=convo)
        print(context)
        print("\nLessons from past episodes:", episodes.lessons())
        leaked = any("sk-abc" in m.content for m in store.recent(50))
        print("Secret stored?", leaked)
        store.close()


if __name__ == "__main__":
    main()
