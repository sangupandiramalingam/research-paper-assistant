import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
import rag


class Pipeline(unittest.TestCase):
    def test_index_lifecycle(self):
        with TemporaryDirectory() as folder, patch.object(rag, "PAPERS", Path(folder)), \
                patch.object(rag, "PyPDFLoader") as loader:
            model = DeterministicFakeEmbedding(size=8)
            loader.return_value.load.side_effect = lambda: [
                Document(page_content="sample", metadata={"page": 0})]
            for name in ("a.pdf", "b.pdf"):
                (Path(folder) / name).touch()
            store, warnings = rag.process_papers(model)
            self.assertFalse(warnings)
            store, _ = rag.process_papers(model, store)
            self.assertEqual(loader.call_count, 2)
            self.assertEqual([rag.label(d) for d in rag.retrieve(store, "sample", ["b.pdf"])],
                             ["[b.pdf, page 1]"])
            (Path(folder) / "a.pdf").unlink()
            (Path(folder) / "b.pdf").write_bytes(b"changed")
            store, _ = rag.process_papers(model, store)
            self.assertEqual(loader.call_count, 3)
            self.assertEqual(store.index.ntotal, 1)
            self.assertEqual(rag.paper_names(store), ["b.pdf"])

    def test_empty_selection(self):
        llm = Mock()
        self.assertEqual(rag.answer_question(Mock(), llm, "why", [])[1:], ([], []))
        llm.invoke.assert_not_called()

    def test_unknown_citation(self):
        doc = Document(page_content="sample", metadata={"paper": "a.pdf", "page": 2})
        llm = Mock()
        llm.invoke.return_value.content = "See [a.pdf, page 2] and [b.pdf, page 7]"
        answer, cited = rag.generate(llm, "what", [doc])
        self.assertIn("unverified", answer)
        self.assertEqual(cited, [doc])
