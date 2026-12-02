import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from metric_toolkit.config import DecisionConfig, ParsingConfig
from metric_toolkit.typed_decision import load_predictor


class IngestionFallbackTests(unittest.TestCase):
    def test_auto_ocr_uses_torch_cuda_only_with_free_memory_and_cpu_otherwise(self):
        from metric_toolkit.documents import MIN_OCR_CUDA_FREE_BYTES, resolve_ocr_runtime

        self.assertEqual(
            resolve_ocr_runtime("auto", "auto", cuda_status=(True, MIN_OCR_CUDA_FREE_BYTES)),
            ("torch", "cuda"),
        )
        with self.assertLogs("metric_toolkit.documents", level="WARNING"):
            self.assertEqual(
                resolve_ocr_runtime(
                    "auto", "auto", cuda_status=(True, MIN_OCR_CUDA_FREE_BYTES - 1)
                ),
                ("torch", "cpu"),
            )
        self.assertEqual(
            resolve_ocr_runtime("auto", "auto", cuda_status=(False, 0)), ("torch", "cpu")
        )
        self.assertEqual(
            resolve_ocr_runtime("onnxruntime", "cpu", cuda_status=(True, 0)),
            ("onnxruntime", "cpu"),
        )

    def test_explicit_cuda_ocr_errors_when_cuda_is_unavailable(self):
        from metric_toolkit.documents import resolve_ocr_runtime

        with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
            resolve_ocr_runtime("auto", "cuda", cuda_status=(False, 0))

    def test_generic_docling_converter_routes_rapidocr_to_torch(self):
        from metric_toolkit.documents import _docling_converter

        class PipelineOptions:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class PdfFormatOption:
            def __init__(self, **kwargs):
                self.pipeline_options = kwargs["pipeline_options"]

        captured = {}

        class DocumentConverter:
            def __init__(self, format_options):
                captured.update(format_options["pdf"].pipeline_options.__dict__)

        modules = {
            "docling.document_converter": SimpleNamespace(
                DocumentConverter=DocumentConverter, PdfFormatOption=PdfFormatOption
            ),
            "docling.datamodel.base_models": SimpleNamespace(
                InputFormat=SimpleNamespace(PDF="pdf")
            ),
            "docling.datamodel.pipeline_options": SimpleNamespace(
                PdfPipelineOptions=PipelineOptions,
                AcceleratorOptions=lambda **kwargs: SimpleNamespace(**kwargs),
                AcceleratorDevice=SimpleNamespace(CPU="cpu", CUDA="cuda"),
                RapidOcrOptions=lambda **kwargs: SimpleNamespace(**kwargs),
            ),
        }
        with patch.dict(sys.modules, modules):
            _docling_converter(True, True, "cuda", "torch")
        self.assertTrue(captured["do_ocr"])
        self.assertEqual(captured["ocr_options"].backend, "torch")
        self.assertEqual(captured["accelerator_options"].device, "cuda")

    def test_cuda_ocr_failure_retries_this_document_on_cpu(self):
        from metric_toolkit.documents import _run_docling_with_fallback

        config = ParsingConfig(backend="docling", device="auto", ocr_backend="auto")
        result = object()
        torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
        for message in ("CUDA out of memory", "Failed to initialize NVIDIA driver"):
            calls = []

            def convert(path, cfg, device, backend):
                calls.append((path, device, backend))
                if device == "cuda":
                    raise RuntimeError(message)
                return result

            with patch("metric_toolkit.documents._run_docling", side_effect=convert):
                with patch.dict(sys.modules, {"torch": torch}):
                    self.assertIs(
                        _run_docling_with_fallback("doc.pdf", config, "cuda", "torch"),
                        result,
                    )
            self.assertEqual(calls, [("doc.pdf", "cuda", "torch"), ("doc.pdf", "cpu", "torch")])

    def test_embedding_batch_halves_until_cuda_batch_fits(self):
        from haystack import Document
        from metric_toolkit.haystack_retrieval import embed_documents

        class Encoder:
            device = "cuda:0"

            def __init__(self):
                self.batch_sizes = []

            def encode_document(self, texts, *, batch_size, **kwargs):
                self.batch_sizes.append(batch_size)
                if batch_size > 2:
                    raise RuntimeError("CUDA out of memory")
                return [[float(index)] for index, _ in enumerate(texts)]

        class Store:
            def __init__(self):
                self.written = []

            def write_documents(self, documents, policy):
                self.written.extend(documents)

        encoder = Encoder()
        store = Store()
        documents = [Document(content="first"), Document(content="second")]
        embed_documents(store, documents, encoder, 8)
        self.assertEqual(encoder.batch_sizes, [8, 4, 2])
        self.assertEqual(len(store.written), 2)
        self.assertEqual([doc.embedding for doc in store.written], [[0.0], [1.0]])

    def test_decision_auto_uses_resolved_cpu_fallback(self):
        calls = []

        class CrossEncoder:
            def __init__(self, model, **kwargs):
                calls.append((model, kwargs))

        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            float32=object(),
        )
        config = DecisionConfig(model="reranker", device="auto", precision="float32")
        with patch.dict(
            sys.modules,
            {
                "torch": torch,
                "sentence_transformers": SimpleNamespace(CrossEncoder=CrossEncoder),
            },
        ):
            load_predictor(config)
        self.assertEqual(calls[0][1]["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
