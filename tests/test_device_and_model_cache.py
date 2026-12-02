import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from metric_toolkit.config import EmbeddingConfig
from metric_toolkit.dense import _resolve_device, load_encoder, _load_encoder_cached
from metric_toolkit.documents import _docling_converter


class DeviceAndModelCacheTests(unittest.TestCase):
    def tearDown(self):
        _load_encoder_cached.cache_clear()
        _docling_converter.cache_clear()

    def test_auto_embedding_selects_cuda_or_explicit_cpu_fallback(self):
        with patch.dict(
            sys.modules, {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))}
        ):
            self.assertEqual(_resolve_device("auto"), "cuda")
        with patch.dict(
            sys.modules,
            {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))},
        ):
            self.assertEqual(_resolve_device("auto"), "cpu")

    def test_explicit_unavailable_cuda_fails_instead_of_silent_fallback(self):
        with patch.dict(
            sys.modules,
            {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))},
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                _resolve_device("cuda")

    def test_auto_device_is_validated_in_embedding_configuration(self):
        self.assertEqual(EmbeddingConfig(model="model", device="auto").device, "auto")
        with self.assertRaisesRegex(ValueError, "embedding device"):
            EmbeddingConfig(device="not-a-device")

    def test_embedding_model_is_reused_for_same_model_and_device(self):
        calls = []

        class Encoder:
            def __init__(self, model, **kwargs):
                calls.append((model, kwargs))

        with patch.dict(
            sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=Encoder)}
        ):
            first = load_encoder(EmbeddingConfig(model="model", revision="rev", device="cpu"))
            second = load_encoder(EmbeddingConfig(model="model", revision="rev", device="cpu"))
        self.assertIs(first, second)
        self.assertEqual(len(calls), 1)

    def test_encoder_initializes_once_for_concurrent_threads(self):
        calls = []
        barrier = Barrier(6)

        class Encoder:
            def __init__(self, model, **kwargs):
                time.sleep(0.02)
                calls.append(model)

        def load(_):
            barrier.wait()
            return load_encoder(EmbeddingConfig(model="shared", device="cpu"))

        with patch.dict(
            sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=Encoder)}
        ):
            with ThreadPoolExecutor(max_workers=6) as pool:
                encoders = list(pool.map(load, range(6)))
        self.assertTrue(all(encoder is encoders[0] for encoder in encoders))
        self.assertEqual(calls, ["shared"])

    def test_separate_document_indexes_share_the_cached_encoder(self):
        from metric_toolkit.config import RetrievalConfig, ToolkitConfig
        from metric_toolkit.ranking import DocumentIndex

        calls = []

        class Encoder:
            def __init__(self, model, **kwargs):
                calls.append(model)

        config = ToolkitConfig(
            retrieval=RetrievalConfig(strategy="dense"),
            embedding=EmbeddingConfig(model="shared", device="cpu"),
        )
        with patch.dict(
            sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=Encoder)}
        ):
            with patch("metric_toolkit.ranking.DenseIndex") as index:
                index.return_value.rank.return_value = [{"page": "1", "score": 1.0}]
                DocumentIndex({"1": "first document"}, config).dense_rank("query")
                DocumentIndex({"1": "second document"}, config).dense_rank("query")
        self.assertEqual(calls, ["shared"])

    def test_docling_converter_is_reused_and_reconfigured_only_when_settings_change(self):
        calls = []
        converter = SimpleNamespace(convert=lambda path: None)

        class DocumentConverter:
            def __init__(self, **kwargs):
                calls.append(kwargs)
                self.instance = converter

            def convert(self, path):
                return converter.convert(path)

        modules = {
            "docling.document_converter": SimpleNamespace(
                DocumentConverter=DocumentConverter,
                PdfFormatOption=lambda **kwargs: kwargs,
            ),
            "docling.datamodel.base_models": SimpleNamespace(
                InputFormat=SimpleNamespace(PDF="pdf")
            ),
            "docling.datamodel.pipeline_options": SimpleNamespace(
                PdfPipelineOptions=lambda **kwargs: kwargs,
                AcceleratorOptions=lambda **kwargs: kwargs,
                AcceleratorDevice=SimpleNamespace(AUTO="auto", CPU="cpu"),
            ),
        }
        with patch.dict(sys.modules, modules):
            first = _docling_converter(False, True, "auto")
            second = _docling_converter(False, True, "auto")
            changed = _docling_converter(True, True, "auto")
        self.assertIs(first, second)
        self.assertIsNot(first, changed)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
