import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from backend.config import Settings
from backend.schemas import ChatRequest
from backend.service import CampusChatService
from handlers.regulation_handler import try_regulation_direct_answer


class UnusedProvider:
    def get(self):  # pragma: no cover - category tests must not use Chroma
        raise AssertionError("Vector store should not be used for unsupported queries")


class CampusChatServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = CampusChatService(Settings(), UnusedProvider())

    def test_category_detection_keeps_supported_categories(self):
        self.assertEqual(self.service._category_for(ChatRequest(message="Show my Monday timetable")), "Timetable")
        self.assertEqual(self.service._category_for(ChatRequest(message="What is Unit 2 in compiler design?")), "Syllabus")
        self.assertEqual(self.service._category_for(ChatRequest(message="Explain attendance regulation")), "Regulations")
        self.assertEqual(self.service._category_for(ChatRequest(message="Latest placement company")), "Placements")

    def test_unsupported_query_never_reaches_retrieval(self):
        answer, category, sources = self.service.answer(ChatRequest(message="Who won the world cup?"))
        self.assertIsNone(category)
        self.assertEqual(sources, [])
        self.assertIn("not available", answer)

    def test_regulation_handler_returns_document_text_only(self):
        class Document:
            metadata = {"doc_type": "regulations"}
            page_content = "1. Attendance is compulsory. Students below 75% attendance are not eligible."

        answer = try_regulation_direct_answer("What is the attendance rule?", [Document()])
        self.assertIn("Attendance is compulsory", answer)

    def test_v2_source_metadata_is_returned_in_chat_sources(self):
        document = SimpleNamespace(page_content="Synthetic result", metadata={
            "source_path": "regulations/rules.pdf", "page_number": 2, "doc_type": "regulations",
        })

        class Lease:
            router = SimpleNamespace(invoke=lambda _payload: {"answer": "Synthetic", "source_documents": [document]})

        class Provider:
            @contextmanager
            def acquire(self):
                yield Lease()

        service = CampusChatService(Settings(groq_api_key="synthetic"), Provider())
        _, _, sources = service.answer(ChatRequest(message="Attendance rule", category="Regulations"))
        self.assertEqual((sources[0].source, sources[0].page, sources[0].doc_type),
                         ("regulations/rules.pdf", 2, "regulations"))
