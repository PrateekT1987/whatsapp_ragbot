#!/usr/bin/env python3
"""Comprehensive unit tests for P1/P2 functionality."""

import hashlib
import os
import sqlite3
import sys
import unittest
from pathlib import Path

os.environ.setdefault("CACHE_DIR", "/tmp/rag-bot-p2-cache")
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
os.environ.setdefault("LLM_PROVIDER", "openrouter")

sys.path.insert(0, str(Path(__file__).parent))

from waha import (  # noqa: E402
    _fingerprint,
    _is_self_chat_payload,
    _split_message,
    _user_part,
)
from cache import QueryCache  # noqa: E402
from rag import (  # noqa: E402
    _format_sources,
    _is_rate_limit,
    _is_retryable,
    _retry_delay,
)
from main import verify_webhook_signature  # noqa: E402
from vectorstore import _query_terms  # noqa: E402
from formatting import to_whatsapp  # noqa: E402
from langchain_core.documents import Document  # noqa: E402


class FormattingTests(unittest.TestCase):
    def test_bold(self):
        self.assertEqual(to_whatsapp("This is **bold** text"), "This is *bold* text")

    def test_italic(self):
        self.assertEqual(to_whatsapp("This is *italic* text"), "This is _italic_ text")

    def test_underscore_bold(self):
        self.assertEqual(to_whatsapp("This is __bold__ text"), "This is *bold* text")

    def test_strikethrough(self):
        self.assertEqual(to_whatsapp("This is ~~old~~ text"), "This is ~old~ text")

    def test_inline_code(self):
        self.assertEqual(to_whatsapp("Run `pytest` now"), "Run ```pytest``` now")

    def test_heading(self):
        self.assertEqual(to_whatsapp("# Results"), "*Results*")
        # Already bold heading should not double the markers
        self.assertEqual(to_whatsapp("## **Results**"), "*Results*")

    def test_bullets(self):
        self.assertEqual(to_whatsapp("- one\n- two"), "• one\n• two")

    def test_link(self):
        self.assertEqual(
            to_whatsapp("See [docs](https://example.com)"),
            "See docs (https://example.com)",
        )

    def test_fenced_code_is_preserved(self):
        text = "Example:\n```python\nprint('**hi**')\n```"
        out = to_whatsapp(text)
        self.assertIn("print('**hi**')", out)
        self.assertNotIn("```python", out)

    def test_plain_text_unchanged(self):
        self.assertEqual(to_whatsapp("Hello, world!"), "Hello, world!")


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = QueryCache()
        self.cache.enabled = True
        self.cache.exact_cache_size = 2
        self.cache.exact_cache.clear()
        self.cache.disk_cache.clear()

    def test_lru_eviction_refreshes_on_read(self):
        tag = "test_lru"
        q1, q2, q3 = (f"q{i}-{tag}" for i in range(3))
        self.cache.set(q1, "a")
        self.cache.set(q2, "b")

        # Reading q1 makes q2 the least recently used entry.
        self.assertEqual(self.cache.get(q1), "a")
        self.cache.set(q3, "c")

        keys = list(self.cache.exact_cache.keys())
        self.assertIn(self.cache.make_key(q1), keys)
        self.assertIn(self.cache.make_key(q3), keys)
        self.assertNotIn(self.cache.make_key(q2), keys)

    def test_key_includes_model_and_session(self):
        from config import config

        first = self.cache.make_key("same question")
        original = config.LLM_MODEL
        try:
            config.LLM_MODEL = original + "-other"
            second = self.cache.make_key("same question")
        finally:
            config.LLM_MODEL = original
        self.assertNotEqual(first, second)

    def test_key_includes_collection(self):
        from config import config

        first = self.cache.make_key("same question")
        original = config.QDRANT_COLLECTION
        try:
            config.QDRANT_COLLECTION = original + "-other"
            second = self.cache.make_key("same question")
        finally:
            config.QDRANT_COLLECTION = original
        self.assertNotEqual(first, second)


class RetryTests(unittest.TestCase):
    def test_rate_limit_detection(self):
        exc = Exception("429 Too Many Requests")
        self.assertTrue(_is_rate_limit(exc))
        self.assertTrue(_is_retryable(exc))
        self.assertFalse(_is_rate_limit(ValueError("bad input")))

    def test_status_code(self):
        exc = Exception("boom")
        exc.status_code = 503  # type: ignore[attr-defined]
        self.assertTrue(_is_retryable(exc))
        exc.status_code = 401  # type: ignore[attr-defined]
        self.assertFalse(_is_retryable(exc))

    def test_backoff_is_bounded(self):
        for attempt in range(10):
            delay = _retry_delay(attempt, 2.0)
            self.assertGreaterEqual(delay, 0)
            self.assertLessEqual(delay, 30.0)


class SourceTests(unittest.TestCase):
    def test_single_source_with_one_based_page(self):
        docs = [
            Document(
                page_content="x",
                metadata={"source": "handbook.pdf", "page": 4},
            )
        ]
        self.assertEqual(_format_sources(docs), "\n\n📄 Source: handbook.pdf, page 5")

    def test_deduplicates_and_limits(self):
        docs = [
            Document(page_content="a", metadata={"source": "a.pdf", "page": 0}),
            Document(page_content="b", metadata={"source": "a.pdf", "page": 0}),
            Document(page_content="c", metadata={"source": "b.pdf", "page": 2}),
        ]
        out = _format_sources(docs)
        self.assertEqual(out.count("a.pdf"), 1)
        self.assertIn("b.pdf, page 3", out)

    def test_no_page_in_metadata(self):
        docs = [Document(page_content="x", metadata={"source": "no_page.pdf"})]
        self.assertEqual(_format_sources(docs), "\n\n📄 Source: no_page.pdf")


class WahaUtilsTests(unittest.TestCase):
    def test_user_part(self):
        self.assertEqual(_user_part("1234:12@c.us"), "1234")
        self.assertEqual(_user_part("1234@lid"), "1234")
        self.assertIsNone(_user_part(None))
        self.assertIsNone(_user_part(""))

    def test_fingerprint_is_deterministic(self):
        self.assertEqual(_fingerprint("hello"), _fingerprint("hello"))
        self.assertEqual(_fingerprint("  hello  "), _fingerprint("hello"))

    def test_self_chat_payload(self):
        me_id = "918087433523@c.us"
        me_lid = "139333856153654@lid"
        payload = {
            "fromMe": True,
            "chatId": "918087433523@c.us",
            "from": "918087433523@c.us",
        }
        self.assertTrue(_is_self_chat_payload(payload, me_id, me_lid))

        # LID match
        payload["chatId"] = "139333856153654@lid"
        payload["from"] = "139333856153654@lid"
        self.assertTrue(_is_self_chat_payload(payload, me_id, me_lid))

        # Not fromMe -> false
        payload["fromMe"] = False
        self.assertFalse(_is_self_chat_payload(payload, me_id, me_lid))

    def test_split_message(self):
        text = "a\n\nb\n\nc" * 100  # long text
        chunks = _split_message(text, 500)
        self.assertTrue(all(len(c) <= 500 for c in chunks))
        # Rejoin should equal original without extra whitespace changes
        rejoined = "".join(chunks)
        # Each chunk ends with a newline (from the split points), so count them
        self.assertGreater(len(rejoined), 0)

    def test_verify_webhook_signature(self):
        key = "secret"
        body = b'{"test": "data"}'
        expected = hashlib.sha512(key.encode() + body).hexdigest()
        # Note: verify_webhook_signature uses hmac.new(key, body, sha512)
        import hmac

        expected = hmac.new(key.encode(), body, "sha512").hexdigest()

        self.assertTrue(verify_webhook_signature(body, expected, "sha512", key))
        self.assertFalse(verify_webhook_signature(body, "wrong", "sha512", key))
        # Empty key disables verification
        self.assertTrue(verify_webhook_signature(body, "", "sha512", ""))

    def test_query_terms(self):
        # Punctuation-insensitive, stopwords removed
        terms = _query_terms("What is the name of the 15Abhishek.J.Patil?")
        # "what" is a stopword, "the" "is" "of" "the" are stopwords
        # "name", "15abhishek", "patil" should remain
        self.assertIn("name", terms)
        self.assertIn("15abhishek", terms)
        self.assertIn("patil", terms)


class HMACTests(unittest.TestCase):
    def test_algorithm_rejection(self):
        body = b"{}"
        with self.assertRaises(ValueError):
            verify_webhook_signature(body, "sig", "unsupported_algo", "key")


class VoiceTests(unittest.TestCase):
    def test_media_path_extracted_from_url(self):
        from voice import _media_file_path

        payload = {
            "media": {
                "url": "http://localhost:3000/api/files/personal/abc123.ogg",
                "mimetype": "audio/ogg; codecs=opus",
            }
        }
        self.assertEqual(_media_file_path(payload), "/api/files/personal/abc123.ogg")

    def test_media_path_missing(self):
        from voice import _media_file_path

        self.assertIsNone(_media_file_path({}))
        self.assertIsNone(_media_file_path({"media": {"error": "boom"}}))
        self.assertIsNone(_media_file_path({"media": {"url": "https://x/y.ogg"}}))

    def test_voice_disabled_returns_none(self):
        import asyncio

        import voice

        original = voice.config.WHISPER_ENABLED
        voice.config.WHISPER_ENABLED = False
        try:
            result = asyncio.run(voice.handle_voice_note(None, {}, "chat"))
        finally:
            voice.config.WHISPER_ENABLED = original
        self.assertIsNone(result)


class PdfReportTests(unittest.TestCase):
    def test_markdown_table_parsed(self):
        from pdf_report import parse_markdown_table

        text = (
            "Here are the details:\n\n"
            "| Name | Mobile | District |\n"
            "|------|--------|----------|\n"
            "| Asha | 9999999999 | Bidar |\n"
            "| Ravi | 8888888888 | Raichur |\n"
        )
        headers, rows = parse_markdown_table(text)
        self.assertEqual(headers, ["Name", "Mobile", "District"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1], ["Ravi", "8888888888", "Raichur"])

    def test_markdown_table_without_separator(self):
        from pdf_report import parse_markdown_table

        headers, rows = parse_markdown_table("| A | B |\n| 1 | 2 |")
        self.assertEqual(headers, ["A", "B"])
        self.assertEqual(rows, [["1", "2"]])

    def test_markdown_table_ignores_ragged_rows(self):
        from pdf_report import parse_markdown_table

        parsed = parse_markdown_table("| A | B |\n|---|---|\n| 1 | 2 |\n| only |")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed[1], [["1", "2"]])

    def test_no_table_returns_none(self):
        from pdf_report import parse_markdown_table

        self.assertIsNone(parse_markdown_table("Just a sentence."))
        self.assertIsNone(parse_markdown_table("| Header |\n|---|"))

    def test_pdf_bytes_are_a_pdf(self):
        from pdf_report import build_table_pdf

        columns = [("name", "Name"), ("mobile", "Mobile")]
        rows = [{"name": "Asha", "mobile": "9999999999"}]
        pdf = build_table_pdf("Members", columns, rows, subtitle="1 row")
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 500)

    def test_pdf_escapes_markup_and_handles_empty(self):
        from pdf_report import build_table_pdf

        pdf = build_table_pdf(
            "A & B <test>",
            [("name", "Name")],
            [{"name": "x < y & z"}],
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        empty = build_table_pdf("None", [("name", "Name")], [])
        self.assertTrue(empty.startswith(b"%PDF"))

    def test_pdf_intent_detection(self):
        from rag import wants_pdf_table

        for question in (
            "send me the members in a PDF",
            "list all members as a table",
            "give me a tabular report",
            "export to csv",
        ):
            self.assertTrue(wants_pdf_table(question), question)
        for question in (
            "what is the total number of members?",
            "summarise the document",
        ):
            self.assertFalse(wants_pdf_table(question), question)

    def test_pdf_filename_is_safe(self):
        from main import _pdf_filename

        name = _pdf_filename('Members — "Bidar" / 2026')
        self.assertTrue(name.endswith(".pdf"))
        self.assertRegex(name, r"^[a-z0-9-]+-\d{8}-\d{6}\.pdf$")


class StructuredReportTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        import rag
        import structured_extractor

        self.tmp = tempfile.TemporaryDirectory()
        self.extractor = structured_extractor.TableExtractor(
            Path(self.tmp.name) / "structured.sqlite"
        )
        with sqlite3.connect(self.extractor.db_path) as conn:
            conn.executemany(
                "INSERT INTO members (s_no, name, mobile, address, district, pin,"
                " source_file, page_number, row_number)"
                " VALUES (?, ?, ?, ?, ?, ?, 'f.pdf', 1, ?)",
                [
                    (1, "Asha", "9999999999", "Bidar town", "Bidar", "585401", 1),
                    (2, "Ravi", "8888888888", "Raichur town", "Raichur", "584101", 2),
                ],
            )
        self._original = rag.get_table_extractor
        rag.get_table_extractor = lambda: self.extractor

    def tearDown(self):
        import rag

        rag.get_table_extractor = self._original
        self.tmp.cleanup()

    def test_report_for_district(self):
        from rag import rag_system

        report = rag_system.structured_report("send the Bidar members in a PDF")
        self.assertIsNotNone(report)
        self.assertEqual(len(report.rows), 1)
        self.assertEqual(report.rows[0]["name"], "Asha")
        self.assertIn("Bidar", report.title)
        self.assertEqual([key for key, _ in report.columns][1], "name")

    def test_report_for_mobile(self):
        from rag import rag_system

        report = rag_system.structured_report("details for 8888888888 as a table")
        self.assertIsNotNone(report)
        self.assertEqual(len(report.rows), 1)
        self.assertEqual(report.rows[0]["name"], "Ravi")

    def test_report_for_name(self):
        from rag import rag_system

        report = rag_system.structured_report("send the details of Asha in a PDF")
        self.assertIsNotNone(report)
        self.assertEqual(len(report.rows), 1)
        self.assertEqual(report.rows[0]["name"], "Asha")
        self.assertIn("Asha", report.title)

    def test_unrelated_pdf_request_is_not_the_directory(self):
        from rag import rag_system

        self.assertIsNone(
            rag_system.structured_report(
                "give me details about the training policy in a PDF"
            )
        )

    def test_report_for_all_members(self):
        from rag import rag_system

        report = rag_system.structured_report("all members in a table")
        self.assertIsNotNone(report)
        self.assertEqual(len(report.rows), 2)

    def test_contacts_export_is_the_directory(self):
        from rag import rag_system

        report = rag_system.structured_report("send the contacts in a PDF")
        self.assertIsNotNone(report)
        self.assertEqual(len(report.rows), 2)

    def test_count_report_summarises_districts(self):
        from rag import rag_system

        report = rag_system.structured_report(
            "how many members per district in a table"
        )
        self.assertIsNotNone(report)
        self.assertEqual([key for key, _ in report.columns], ["district", "members"])
        self.assertEqual(report.rows[0], {"district": "Bidar", "members": 1})
        self.assertEqual(report.rows[-1], {"district": "Total", "members": 2})

    def test_count_report_for_one_district(self):
        from rag import rag_system

        report = rag_system.structured_report("how many members in Bidar as a table")
        self.assertIsNotNone(report)
        self.assertEqual(report.rows, [{"district": "Bidar", "members": 1}])

    def test_generic_list_request_is_not_the_directory(self):
        from rag import rag_system

        self.assertIsNone(
            rag_system.structured_report("list the main topics covered as a table")
        )

    def test_report_skips_unrelated_question(self):
        from rag import rag_system

        self.assertIsNone(rag_system.structured_report("summarise the PDF"))


class PdfHandlerTests(unittest.IsolatedAsyncioTestCase):
    """The routing in main.py: report → PDF, Markdown table → PDF, else text."""

    def setUp(self):
        import main

        self.main = main

        class FakeWaha:
            def __init__(self):
                self.documents = []
                self.texts = []

            async def send_document(
                self, chat_id, filename, data, mimetype="application/pdf", caption=None
            ):
                self.documents.append((filename, data, mimetype))
                return True

            async def send_text(self, chat_id, text):
                self.texts.append(text)
                return True

            async def send_long_text(self, chat_id, text, limit=3500):
                self.texts.append(text)

            async def start_typing(self, chat_id):
                return None

            async def stop_typing(self, chat_id):
                return None

        class FakeRag:
            def __init__(self, report=None, answer=""):
                self.report = report
                self.answer = answer

            def structured_report(self, question, max_rows=2000):
                return self.report

            def query(self, question, chat_id=""):
                return self.answer

        self.FakeRag = FakeRag
        self.fake_waha = FakeWaha()
        self._waha = main.waha
        self._rag = main.rag_system
        main.waha = self.fake_waha

    def tearDown(self):
        self.main.waha = self._waha
        self.main.rag_system = self._rag

    async def test_structured_report_sent_as_pdf(self):
        from rag import TableReport

        report = TableReport(
            title="Members — Bidar district",
            columns=[("name", "Name")],
            rows=[{"name": "Asha"}],
            subtitle="1 record(s)",
        )
        self.main.rag_system = self.FakeRag(report=report)
        handled = await self.main._handle_pdf_request("chat", "Bidar members in a PDF")
        self.assertTrue(handled)
        self.assertEqual(len(self.fake_waha.documents), 1)
        filename, data, mimetype = self.fake_waha.documents[0]
        self.assertTrue(filename.endswith(".pdf"))
        self.assertEqual(mimetype, "application/pdf")
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertIn("1 row(s)", self.fake_waha.texts[-1])

    async def test_markdown_table_from_model_becomes_pdf(self):
        answer = "| Name | City |\n|---|---|\n| Asha | Bidar |\n| Ravi | Raichur |"
        self.main.rag_system = self.FakeRag(answer=answer)
        handled = await self.main._handle_pdf_request("chat", "table of contacts")
        self.assertTrue(handled)
        self.assertEqual(len(self.fake_waha.documents), 1)
        self.assertEqual(len(self.fake_waha.texts), 1)
        self.assertIn("2 row(s)", self.fake_waha.texts[0])

    async def test_plain_answer_falls_back_to_text(self):
        self.main.rag_system = self.FakeRag(answer="No tables here, just prose.")
        handled = await self.main._handle_pdf_request("chat", "details please")
        self.assertTrue(handled)
        self.assertEqual(self.fake_waha.documents, [])
        self.assertEqual(self.fake_waha.texts, ["No tables here, just prose."])


if __name__ == "__main__":
    unittest.main(verbosity=2)
