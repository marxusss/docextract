import io
import json
import unittest

from metric_toolkit.config import DecisionConfig, RetrievalConfig, ToolkitConfig
from metric_toolkit.ranking import DocumentIndex
from metric_toolkit.typed_decision import (
    TypedDecisionPredictor,
    relevance_probability,
    request_systemone,
)


class TypedDecisionTests(unittest.TestCase):
    def test_systemone_contract_and_page_ranking(self):
        seen = []

        def call(body):
            seen.append(body)
            self.assertEqual(body["questions"]["relevant"]["type"], "noul")
            return {
                "answers": {
                    "relevant": {
                        "type": "noul",
                        "noul": 0.9 if body["state"]["page_text"] == "evidence" else 0.1,
                    }
                }
            }

        index = DocumentIndex(
            {"1": "noise", "2": "evidence", "3": ""},
            ToolkitConfig(retrieval=RetrievalConfig(strategy="decision")),
            predictor=TypedDecisionPredictor(call),
        )
        self.assertEqual([r["page"] for r in index.rank("Debt?")], ["2", "1", "3"])
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0]["state"]["question"], "Debt?")

    def test_invalid_probability_is_not_a_valid_negative(self):
        for value in (-0.01, 1.01, float("nan"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                relevance_probability({"answers": {"relevant": {"noul": value}}})

    def test_local_endpoint_only(self):
        from metric_toolkit.errors import ModelError

        remote = DecisionConfig(
            backend="systemone", base_url="https://example.org/v1", model="clef"
        )
        with self.assertRaises(ModelError):
            request_systemone({}, remote, opener=lambda *a, **k: self.fail("remote request"))
        local = DecisionConfig(
            backend="systemone", base_url="http://127.0.0.1:9931/v1", model="clef"
        )

        def opener(request, timeout):
            self.assertEqual(request.full_url, local.base_url + "/systemone")
            self.assertEqual(json.loads(request.data)["model"], "clef")
            return io.BytesIO(b'{"answers":{"relevant":{"noul":0.8}}}')

        self.assertEqual(relevance_probability(request_systemone({}, local, opener=opener)), 0.8)
