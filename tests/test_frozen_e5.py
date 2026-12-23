import unittest
from virobust.frozen_e5 import fixed_cases, aggregate


class FrozenPilotTests(unittest.TestCase):
    def test_cases_do_not_take_labels_and_candidate_membership_stays_fixed(self):
        docs = {"a": "Đường đẹp", "b": "Đường đẹp ở Cần Thơ", "c": "Sen vàng"}
        cases = fixed_cases(docs, {"q": "Đường đẹp"})
        self.assertEqual(len(cases), 4)

        class FakeEncoder:
            def encode(self, texts):
                return [[1., 0.] if "Cần" in text or text.startswith("query:") else [0., 1.]
                        for text in texts]

        labels = {"q": {"b": 1}}
        rows, _, _ = aggregate(cases, labels, FakeEncoder(), docs)
        for variant in ("clean", "diacritics", "typo", "ocr"):
            lookup = {row["method"]: row for row in rows if row["variant"] == variant}
            self.assertEqual(lookup["lexical_rrf"]["recall_20"], lookup["frozen_e5"]["recall_20"])
        preflight, _, _ = aggregate(cases, labels)
        self.assertTrue(all(row["method"] == "lexical_rrf" for row in preflight))
