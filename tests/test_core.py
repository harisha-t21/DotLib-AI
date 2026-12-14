"""Regression tests (no network). Run:  python -m unittest discover -s tests -v"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import config
import structure
from llm_errors import LLMServiceError, classify_error, redact
import rag


def load_entries(name="v3_structured"):

    paths = config.index_paths(name)

    if not paths.entries.is_file():
        raise unittest.SkipTest(f"index {name} not built")

    return [json.loads(x) for x in
            paths.entries.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def wc(text):
    return len(text.split())


class StructureTests(unittest.TestCase):

    def test_split_scalar_declaration_is_repaired(self):
        out, n = structure.normalize_entry_text(
            "Syntax\narea : value\nfloat\n;\nvalue\nA number."
        )
        self.assertIn("area : value /* float */ ;", out)
        self.assertGreater(n, 0)

    def test_split_group_header_is_repaired(self):
        out, _ = structure.normalize_entry_text(
            "Syntax\npin (name\nstring\n) {\n... pin description ...\n}"
        )
        self.assertIn("pin (name /* string */) {", out)
        self.assertIn("}", out.split("\n"))

    def test_multiline_parameter_list(self):
        out, _ = structure.normalize_entry_text(
            "Syntax\nfanout_length ( fanout\nint\n,length\nfloat\n) ;"
        )
        self.assertIn("/* int */", out)
        self.assertTrue(out.rstrip().endswith(") ;"))

    def test_definition_term_is_not_swallowed(self):
        blocks = structure.segment(
            "Syntax\nx : value\nfloat\n;\nvalue\nA floating-point "
            "number representing the thing."
        )
        self.assertEqual([b["kind"] for b in blocks],
                         ["syntax", "prose"])
        self.assertEqual(blocks[1]["lines"][0], "value")

    def test_all_entries_lossless_and_roundtrip(self):
        for e in load_entries("legacy"):
            blocks = structure.segment(e["text"])
            self.assertEqual(structure.join_blocks(blocks), e["text"])
            norm, _ = structure.normalize_entry_text(e["text"])
            self.assertEqual(structure.canonical(norm),
                             structure.canonical(e["text"]),
                             e["anchor"])

    def test_artifacts_removed_from_new_index(self):
        total = sum(structure.count_type_artifacts(e["text"])
                    for e in load_entries())
        self.assertLessEqual(total, 2)

    def test_fitting_code_blocks_never_split(self):
        for e in load_entries():
            blocks = structure.segment(e["text"])
            chunks = structure.pack_blocks(blocks, 380, wc, 20)
            for b in blocks:
                if b["kind"] == "prose":
                    continue
                text = "\n".join(b["lines"])
                if wc(text) <= 380:
                    self.assertTrue(
                        any(text in c["text"] for c in chunks),
                        f"{e['anchor']} {b['kind']} split")

    def test_oversized_code_splits_at_balanced_points(self):
        lines = ["Syntax"] + [
            f"g{i} (x) {{\n a : 1 ;\n}}" for i in range(40)
        ]
        flat = "\n".join(lines).split("\n")
        pieces = structure.split_code_lines(flat, 30, wc, "Syntax")
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            body = "\n".join(piece)
            self.assertEqual(body.count("{"), body.count("}"))
        self.assertTrue(pieces[1][0].startswith("[Syntax, continued]"))

    def test_trim_keeps_syntax_whole(self):
        e = next(x for x in load_entries() if x["anchor"] == "328.31")
        syntax = next(b for b in structure.segment(e["text"])
                      if b["kind"] == "syntax")
        text, truncated = structure.trim_blocks(e["text"], 900)
        self.assertTrue(truncated)
        self.assertIn("\n".join(syntax["lines"]), text)
        self.assertIn(structure.OMISSION, text)

    def test_trim_noop_when_fits(self):
        text, truncated = structure.trim_blocks("short", 100)
        self.assertEqual((text, truncated), ("short", False))


class FakeResponse:
    def __init__(self, content): self.content = content


class FakeError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status_code = status


class ErrorClassificationTests(unittest.TestCase):

    def kind(self, message, status=None):
        return classify_error(FakeError(message, status)).kind

    def test_groq_minute_limit(self):
        info = classify_error(FakeError(
            "Rate limit reached on tokens per minute (TPM): Limit 8000. "
            "Please try again in 4.5s.", 429))
        self.assertEqual(info.kind, "rate_limit")
        self.assertAlmostEqual(info.retry_after, 4.5)

    def test_groq_daily_limit_is_not_retried(self):
        info = classify_error(FakeError(
            "Rate limit reached on tokens per day (TPD). "
            "Please try again in 13m22.176s.", 429))
        self.assertEqual(info.kind, "rate_limit_long")
        self.assertFalse(info.retryable)
        self.assertAlmostEqual(info.retry_after, 802.176, places=2)

    def test_gemini_quota(self):
        self.assertEqual(self.kind(
            "429 RESOURCE_EXHAUSTED. You exceeded your current quota"),
            "quota")

    def test_gemini_retry_delay(self):
        info = classify_error(FakeError(
            "429 RESOURCE_EXHAUSTED {'retryDelay': '12s'}"))
        self.assertEqual(info.kind, "rate_limit")
        self.assertEqual(info.retry_after, 12)

    def test_other_kinds(self):
        self.assertEqual(self.kind("503 UNAVAILABLE high demand", 503),
                         "unavailable")
        self.assertEqual(self.kind("Request too large for model", 413),
                         "too_large")
        self.assertEqual(self.kind("Invalid API Key", 401), "auth")
        self.assertEqual(self.kind(
            "The model `x` does not exist", 404), "model_not_found")
        self.assertEqual(self.kind("Request timed out"), "timeout")
        self.assertEqual(self.kind("something odd"), "other")

    def test_secrets_are_redacted(self):
        self.assertNotIn("gsk_abc123", redact("key gsk_abc123 bad"))
        info = classify_error(FakeError("bad key gsk_abc123XYZ", 401))
        self.assertNotIn("gsk_abc123XYZ", info.detail)


class FakeLLM:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def invoke(self, messages):
        self.calls.append(messages)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return FakeResponse(step)


class StubRetriever:
    def __init__(self, entries):
        self.entries = entries
        self.entry_map = {e["entry_id"]: e for e in entries}
        self.name_index = {}
        for e in entries:
            self.name_index.setdefault(e["name"].lower(), []).append(
                e["entry_id"])

    def retrieve(self, q, top_k=None):
        return self.entries[:top_k or 5]


def make_rag(script):
    system = rag.LibertyRAG.__new__(rag.LibertyRAG)
    entries = load_entries()
    pick = [next(e for e in entries if e["anchor"] == a)
            for a in ("328.31", "330.7", "349.33", "319.21")]
    system.retriever = StubRetriever(pick)
    system.llm = FakeLLM(script)
    slept = []
    system._sleep = slept.append
    return system, slept


class RetryPolicyTests(unittest.TestCase):

    Q = "What is the timing_sense attribute?"

    def test_minute_limit_waits_then_succeeds(self):
        system, slept = make_rag([
            FakeError("Rate limit. Please try again in 2s.", 429), "OK"])
        status = []
        answer, sources = system.ask(self.Q, on_status=status.append)
        self.assertEqual(answer, "OK")
        self.assertEqual(slept, [2.5])
        self.assertTrue(status and "Retrying" in status[0])
        self.assertTrue(sources)

    def test_overload_uses_backoff(self):
        system, slept = make_rag([
            FakeError("503 UNAVAILABLE", 503),
            FakeError("503 UNAVAILABLE", 503), "OK"])
        system.ask(self.Q)
        self.assertEqual(slept, [2, 5])

    def test_quota_fails_fast_with_sources(self):
        system, slept = make_rag([FakeError(
            "429 You exceeded your current quota, check billing", 429)])
        with self.assertRaises(LLMServiceError) as ctx:
            system.ask(self.Q)
        self.assertEqual(ctx.exception.kind, "quota")
        self.assertEqual(slept, [])
        self.assertTrue(ctx.exception.sources)
        self.assertEqual(len(system.llm.calls), 1)

    def test_long_rate_limit_not_waited(self):
        system, slept = make_rag([FakeError(
            "Rate limit (TPD). Please try again in 20m0s.", 429)])
        with self.assertRaises(LLMServiceError) as ctx:
            system.ask(self.Q)
        self.assertEqual(ctx.exception.kind, "rate_limit_long")
        self.assertIn("20m", ctx.exception.user_message)
        self.assertEqual(slept, [])

    def test_gives_up_after_max_attempts(self):
        n = config.LLM_MAX_ATTEMPTS
        system, slept = make_rag(
            [FakeError("503 UNAVAILABLE", 503)] * n)
        with self.assertRaises(LLMServiceError) as ctx:
            system.ask(self.Q)
        self.assertEqual(ctx.exception.kind, "unavailable")
        self.assertEqual(ctx.exception.attempts, n)
        self.assertEqual(len(slept), n - 1)

    def test_too_large_retries_with_smaller_context(self):
        system, slept = make_rag([
            FakeError("Request too large for model", 413), "OK"])
        system.ask("Compare timing_sense and timing_type syntax")
        first, second = (len(c[1][1]) for c in system.llm.calls)
        self.assertLess(second, first)
        self.assertEqual(slept, [])

    def test_auth_error_not_retried(self):
        system, slept = make_rag([FakeError("Invalid API Key", 401)])
        with self.assertRaises(LLMServiceError) as ctx:
            system.ask(self.Q)
        self.assertEqual(ctx.exception.kind, "auth")
        self.assertEqual(len(system.llm.calls), 1)

    def test_fullwidth_citations_are_normalized(self):
        system, _ = make_rag(["Fact\u3010S1\u3011 and [S2], \u3010S3\u3011."])
        answer, _ = system.ask(self.Q)
        self.assertEqual(answer, "Fact[S1] and [S2], [S3].")

    def test_success_path_unchanged(self):
        system, slept = make_rag(["answer text"])
        answer, sources = system.ask(self.Q)
        self.assertEqual(answer, "answer text")
        self.assertEqual(slept, [])
        for key in ("id", "name", "page", "anchor", "chapter",
                    "parent_group", "text", "kind", "manual_version"):
            self.assertIn(key, sources[0])


class BudgetTests(unittest.TestCase):

    def plan(self, q, names=0, matched=0):
        return rag.plan_budget(q, names, matched)

    def test_bounds(self):
        huge = self.plan(
            "compare and list all differences " * 20, 6, 12)
        self.assertEqual(huge.tokens, config.MAX_CONTEXT_TOKENS)
        low = self.plan("x", 1, 1)
        self.assertGreaterEqual(low.tokens, config.MIN_CONTEXT_TOKENS)

    def test_complexity_ordering(self):
        simple = self.plan("What is timing_sense?", 1, 1)
        compare = self.plan("Compare cell_rise and cell_fall", 2, 2)
        dup = self.plan("area attribute", 1, 2)
        self.assertLess(simple.tokens, compare.tokens)
        self.assertLess(simple.tokens, dup.tokens)
        self.assertGreater(compare.top_k, simple.top_k)
        self.assertGreaterEqual(simple.top_k, config.FINAL_TOP_K)

    def test_common_words_are_not_named_constructs(self):
        entries = load_entries()
        stub = StubRetriever(entries)
        names, _ = rag.detect_named_constructs(
            stub, "which attribute gives the type of a timing arc "
                  "in a pin group")
        self.assertNotIn("timing", names)
        self.assertNotIn("type", names)
        names, _ = rag.detect_named_constructs(
            stub, "What is timing_sense?")
        self.assertEqual(names, {"timing_sense"})
        names, _ = rag.detect_named_constructs(
            stub, "the area attribute")
        self.assertEqual(names, {"area"})

    def test_context_respects_budget_and_keeps_syntax(self):
        entries = load_entries()
        pick = [next(e for e in entries if e["anchor"] == a)
                for a in ("319.21", "328.31", "330.7")]
        context, sources = rag.build_context(pick, 2000)
        self.assertLessEqual(len(context), 2000 * 4 * 1.05)
        ts = next(e for e in pick if e["anchor"] == "328.31")
        syntax = next(b for b in structure.segment(ts["text"])
                      if b["kind"] == "syntax")
        self.assertIn("\n".join(syntax["lines"]), context)
        self.assertEqual([s["anchor"] for s in sources],
                         ["319.21", "328.31", "330.7"])
        self.assertTrue(any(s["truncated"] for s in sources))

    def test_small_entries_not_trimmed(self):
        entries = load_entries()
        e = next(x for x in entries if x["anchor"] == "36.22")
        context, sources = rag.build_context([e], 6000)
        self.assertFalse(sources[0]["truncated"])
        self.assertIn(e["text"], context)


class IndexResolutionTests(unittest.TestCase):

    def test_legacy_paths_unchanged(self):
        p = config.index_paths("legacy")
        self.assertEqual(p.entries, config.ENTRIES_PATH)
        self.assertEqual(p.chroma, config.CHROMA_PATH)

    def test_named_index_paths(self):
        p = config.index_paths("abc")
        self.assertEqual(p.root, config.INDEX_ROOT / "abc")

    def test_active_pointer_and_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            pointer = Path(tmp) / "ACTIVE"
            with mock.patch.object(config, "ACTIVE_INDEX_FILE", pointer):
                with mock.patch.dict(os.environ, {"LIBERTY_INDEX": ""}):
                    self.assertEqual(config.active_index_name(), "legacy")
                    pointer.write_text("v9")
                    self.assertEqual(config.active_index_name(), "v9")
                with mock.patch.dict(os.environ, {"LIBERTY_INDEX": "env"}):
                    self.assertEqual(config.active_index_name(), "env")


class RetrievalRegressionTests(unittest.TestCase):
    """Loads the embedding model; slower."""

    def test_known_queries_on_both_indexes(self):
        cases = [
            ("What is the timing_sense attribute?", "328.31"),
            ("What does define_cell_area do?", "36.22"),
            ("Explain the cell_rise group", "349.33"),
            ("Syntax of timing_type and its allowed values", "330.7"),
        ]
        for index in ("legacy", "v3_structured"):
            if not config.index_paths(index).chroma.exists():
                continue
            retriever = rag.LibertyRetriever(index)
            for query, anchor in cases:
                top = [e["anchor"] for e in retriever.retrieve(query)]
                self.assertIn(anchor, top[:3], f"{index}: {query}")

            both = [e["anchor"] for e in
                    retriever.retrieve("area attribute", top_k=5)]
            self.assertIn("94.30", both)
            self.assertIn("101.11", both)


if __name__ == "__main__":
    unittest.main()
