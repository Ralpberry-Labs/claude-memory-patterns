import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentmem import (  # noqa: E402
    EpisodeLog, FactStore, FileMemoryTool, MemoryStore, RollingSummary, Section, SlidingWindow,
    build_context, combined_score, count_tokens, dedupe, extract_explicit, jaccard, recency_weight, redact,
)
from agentmem.store import fts_query  # noqa: E402

DAY = 86400.0


class FakeClock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class TokenTests(unittest.TestCase):
    def test_count(self):
        self.assertEqual(count_tokens(""), 0)
        self.assertEqual(count_tokens("abc"), 1)
        self.assertEqual(count_tokens("a" * 9), 3)


class WindowTests(unittest.TestCase):
    def test_keeps_system_and_latest(self):
        w = SlidingWindow(max_tokens=40)
        w.add("system", "be brief")
        for i in range(20):
            w.add("user", f"message number {i} " * 3)
        view = w.view()
        self.assertEqual(view[0]["role"], "system")
        self.assertIn("19", view[-1]["content"])
        self.assertLess(len(view), 21)
        self.assertTrue(w.dropped())

    def test_tool_results_stay_with_their_call(self):
        w = SlidingWindow(max_tokens=30)
        w.add("user", "x" * 200)
        w.add("assistant", "calling tool", tool_call="t1")
        w.add("tool", "result " * 3, tool_call_id="t1")
        view = w.view()
        roles = [m["role"] for m in view]
        self.assertEqual(roles, ["assistant", "tool"])

    def test_rejects_bad_budget(self):
        with self.assertRaises(ValueError):
            SlidingWindow(0)


class SummaryTests(unittest.TestCase):
    def test_folds_old_turns(self):
        s = RollingSummary(max_tokens=60, keep_recent=2)
        for i in range(10):
            s.add("user", f"Fact {i} is important. Extra words follow here.")
        self.assertGreater(s.folds, 0)
        msgs = s.messages()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Fact 0", msgs[0]["content"])
        self.assertEqual(len(msgs), 3)

    def test_custom_summarizer(self):
        s = RollingSummary(max_tokens=5, keep_recent=1, summarizer=lambda prev, m: f"{len(m)} folded")
        s.add("user", "aaaaaaaaaaaaaaaaaaaaaaaa")
        s.add("user", "bbbbbbbbbbbbbbbbbbbbbbbb")
        self.assertEqual(s.summary, "1 folded")


class ScoringTests(unittest.TestCase):
    def test_recency_half_life(self):
        now = 100 * DAY
        self.assertAlmostEqual(recency_weight(now, now), 1.0)
        self.assertAlmostEqual(recency_weight(now - 30 * DAY, now, 30), 0.5)
        with self.assertRaises(ValueError):
            recency_weight(0, now, 0)

    def test_combined_is_weighted_average(self):
        s = combined_score(relevance=1.0, last_accessed=0, importance=0.0, now=0, weights=(1, 1, 1))
        self.assertAlmostEqual(s, 2 / 3)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.store = MemoryStore(clock=self.clock)

    def tearDown(self):
        self.store.close()

    def test_fts_query_is_safe(self):
        self.assertEqual(fts_query('drop "table" OR x; --'), '"drop" OR "table"')
        self.assertEqual(fts_query("!!"), "")

    def test_add_and_search(self):
        self.store.add("User prefers PostgreSQL over MySQL", importance=0.9)
        self.store.add("The deploy target is Fly.io", importance=0.5)
        self.store.add("User's cat is named Pixel", importance=0.2)
        hits = self.store.search("which database does the user prefer?")
        self.assertTrue(hits)
        self.assertIn("PostgreSQL", hits[0].content)
        self.assertEqual(self.store.get(hits[0].id).access_count, 1)

    def test_recency_breaks_ties(self):
        old = self.store.add("project uses tabs for indentation")
        self.clock.t += 90 * DAY
        new = self.store.add("project uses spaces for indentation")
        hits = self.store.search("indentation", touch=False)
        self.assertEqual([h.id for h in hits], [new, old])

    def test_namespace_isolation_and_forget(self):
        self.store.add("alice likes tea", namespace="alice")
        self.store.add("bob likes tea", namespace="bob")
        self.assertEqual(len(self.store.search("tea", namespace="alice")), 1)
        self.assertEqual(self.store.forget_namespace("alice"), 1)
        self.assertEqual(self.store.search("tea", namespace="alice"), [])
        self.assertEqual(len(self.store.search("tea", namespace="bob")), 1)

    def test_update_reindexes(self):
        mid = self.store.add("favourite editor is vim")
        self.store.update(mid, "favourite editor is helix")
        self.assertEqual(self.store.search("vim"), [])
        self.assertEqual(self.store.search("helix")[0].id, mid)

    def test_prune(self):
        self.store.add("trivia", importance=0.1)
        self.store.add("critical", importance=0.9)
        self.clock.t += 400 * DAY
        self.assertEqual(self.store.prune(older_than_days=365), 1)
        self.assertEqual([m.content for m in self.store.recent()], ["critical"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.store.add("   ")
        with self.assertRaises(ValueError):
            self.store.add("x", importance=2)


class FactTests(unittest.TestCase):
    def test_supersede_keeps_history_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "facts.json"
            facts = FactStore(path)
            facts.set("user", "City", "Berlin")
            facts.set("user", "city", "Lisbon")
            self.assertEqual(facts.get("USER", "city"), "Lisbon")
            self.assertEqual(facts.previous_values("user", "city"), ["Berlin"])
            reloaded = FactStore(path)
            self.assertEqual(reloaded.get("user", "city"), "Lisbon")
            self.assertIn("- city: Lisbon", reloaded.as_prompt("user"))

    def test_low_confidence_does_not_override(self):
        facts = FactStore()
        facts.set("user", "language", "Python", confidence=0.9)
        changed = facts.set("user", "language", "Rust", confidence=0.3, min_confidence_to_override=0.5)
        self.assertFalse(changed)
        self.assertEqual(facts.get("user", "language"), "Python")

    def test_delete(self):
        facts = FactStore()
        facts.set("user", "x", "1")
        self.assertTrue(facts.delete("user", "x"))
        self.assertIsNone(facts.get("user", "x"))


class EpisodeTests(unittest.TestCase):
    def test_record_search_lessons(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = EpisodeLog(Path(tmp) / "ep.jsonl", clock=FakeClock())
            log.record("fix login bug", "patched token refresh", lessons=["Run auth tests first"], success=True)
            log.record("upgrade deps", "rolled back", lessons=["Pin the ORM", "run auth tests first"], success=False)
            with (Path(tmp) / "ep.jsonl").open("a") as fh:
                fh.write("{torn json\n")
            self.assertEqual(len(log.all()), 2)
            self.assertEqual(log.search("login")[0]["task"], "fix login bug")
            self.assertEqual(log.lessons(), ["Pin the ORM", "run auth tests first"])


class ConsolidateTests(unittest.TestCase):
    def test_jaccard_and_dedupe(self):
        self.assertEqual(jaccard("a b", "a b"), 1.0)
        items = ["User likes dark mode", "user likes dark mode!", "Deploys on Fridays are banned"]
        self.assertEqual(dedupe(items), ["user likes dark mode!", "Deploys on Fridays are banned"])


class ExtractTests(unittest.TestCase):
    def test_explicit_statements(self):
        text = "Hi! My name is Dana. Remember that the staging DB is read-only. I prefer pytest over unittest."
        found = extract_explicit(text)
        self.assertIn(("name", "Dana"), found)
        self.assertIn(("note", "the staging DB is read-only"), found)
        self.assertIn(("preference", "pytest over unittest"), found)

    def test_nothing_to_extract(self):
        self.assertEqual(extract_explicit("What time is it?"), [])


class RedactTests(unittest.TestCase):
    def test_redacts_common_secrets(self):
        text = ("mail me at dana@example.com, key sk-abcdefghijklmnopqrstuvwx, "
                "AKIAABCDEFGHIJKLMNOP, password: hunter2, card 4111 1111 1111 1111")
        out = redact(text)
        for secret in ("dana@example.com", "sk-abcdef", "AKIAABCD", "hunter2", "4111 1111"):
            self.assertNotIn(secret, out)
        self.assertIn("[REDACTED:EMAIL]", out)

    def test_leaves_normal_text(self):
        self.assertEqual(redact("Deploy at 10:30 on Tuesday"), "Deploy at 10:30 on Tuesday")


class ContextTests(unittest.TestCase):
    def test_priorities_and_budget(self):
        sections = [
            Section("Profile", ["name: Dana", "tz: Europe/Lisbon"], priority=3),
            Section("Relevant memories", [f"memory {i} " * 5 for i in range(20)], priority=1),
            Section("Instructions", ["answer briefly"], priority=5),
        ]
        out = build_context(sections, budget=60)
        self.assertLessEqual(count_tokens(out), 60 + 5)
        self.assertTrue(out.startswith("## Profile"))
        self.assertIn("## Instructions", out)
        self.assertIn("memory 0", out)
        self.assertNotIn("memory 19", out)


class MemoryToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tool = FileMemoryTool(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cmd(self, **inp):
        return self.tool.handle(inp)

    def test_full_lifecycle(self):
        text, err = self.run_cmd(command="view", path="/memories")
        self.assertFalse(err)
        self.assertIn("/memories", text)
        self.assertEqual(self.run_cmd(command="create", path="/memories/notes.md", file_text="a\nb\nc")[1], False)
        text, _ = self.run_cmd(command="view", path="/memories/notes.md", view_range=[2, -1])
        self.assertIn("     2\tb", text)
        self.assertNotIn("     1\ta", text)
        self.assertFalse(self.run_cmd(command="str_replace", path="/memories/notes.md", old_str="b", new_str="B")[1])
        self.assertFalse(self.run_cmd(command="insert", path="/memories/notes.md", insert_line=0, insert_text="top\n")[1])
        text, _ = self.run_cmd(command="view", path="/memories/notes.md")
        self.assertIn("     1\ttop", text)
        self.assertIn("     3\tB", text)
        self.assertFalse(self.run_cmd(command="rename", old_path="/memories/notes.md", new_path="/memories/sub/n.md")[1])
        listing, _ = self.run_cmd(command="view", path="/memories")
        self.assertIn("/memories/sub/n.md", listing)
        self.assertFalse(self.run_cmd(command="delete", path="/memories/sub")[1])
        text, err = self.run_cmd(command="view", path="/memories/sub/n.md")
        self.assertTrue(err)
        self.assertIn("does not exist", text)

    def test_str_replace_errors(self):
        self.run_cmd(command="create", path="/memories/x.md", file_text="dup\ndup\n")
        text, err = self.run_cmd(command="str_replace", path="/memories/x.md", old_str="dup", new_str="y")
        self.assertTrue(err)
        self.assertIn("Multiple occurrences", text)
        text, err = self.run_cmd(command="str_replace", path="/memories/x.md", old_str="zzz", new_str="y")
        self.assertTrue(err)

    def test_path_traversal_blocked(self):
        for bad in ("/memories/../secret.txt", "/etc/passwd", "/memories/%2e%2e/x", "/memoriesX/a",
                    "/memories/..\\..\\x", "relative.txt"):
            text, err = self.run_cmd(command="create", path=bad, file_text="x")
            self.assertTrue(err, bad)
        self.assertEqual(list(Path(self.tmp.name).parent.glob("secret.txt")), [])

    def test_root_is_protected(self):
        self.assertTrue(self.run_cmd(command="delete", path="/memories")[1])
        self.assertTrue(self.run_cmd(command="rename", old_path="/memories", new_path="/memories/x")[1])

    def test_size_limit_and_unknown_command(self):
        small = FileMemoryTool(self.tmp.name, max_file_bytes=10)
        text, err = small.handle({"command": "create", "path": "/memories/big.md", "file_text": "x" * 11})
        self.assertTrue(err)
        self.assertTrue(self.run_cmd(command="explode", path="/memories")[1])


if __name__ == "__main__":
    unittest.main()
