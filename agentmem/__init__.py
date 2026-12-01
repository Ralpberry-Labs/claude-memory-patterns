"""agentmem: small, dependency-free reference implementations of agent memory patterns.

Each module implements one pattern and can be read on its own:

- window       sliding-window short-term memory under a token budget
- summary      rolling summary of older turns
- store        long-term memory in SQLite with keyword (BM25) search
- scoring      recency x importance x relevance ranking
- profile      semantic facts with history and conflict resolution
- episodes     append-only episodic log of sessions
- consolidate  near-duplicate merging ("reflection-lite")
- extract      rule-based extraction of explicit memories
- redact       scrub secrets and personal data before storing
- context      assemble a prompt from several memory tiers under a budget
- memory_tool  file-backed handler for a /memories tool (view/create/str_replace/...)
"""

from .tokens import count_tokens
from .window import SlidingWindow
from .summary import RollingSummary
from .store import Memory, MemoryStore
from .scoring import recency_weight, combined_score
from .profile import FactStore
from .episodes import EpisodeLog
from .consolidate import jaccard, dedupe
from .extract import extract_explicit
from .redact import redact
from .context import Section, build_context
from .memory_tool import FileMemoryTool, MemoryPathError

__all__ = [
    "count_tokens", "SlidingWindow", "RollingSummary", "Memory", "MemoryStore",
    "recency_weight", "combined_score", "FactStore", "EpisodeLog", "jaccard", "dedupe",
    "extract_explicit", "redact", "Section", "build_context", "FileMemoryTool", "MemoryPathError",
]
