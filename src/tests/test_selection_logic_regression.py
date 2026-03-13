import sys
import unittest
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from embedding.search_classes import QueryInfo, SimilaritySearchResults
from embedding.selection_logic import selection_logic


def build_query_results(
    query_id: int, hits: list[tuple[str, float]]
) -> SimilaritySearchResults:
    results = SimilaritySearchResults(str(query_id))
    for hit_id, score in hits:
        results.add_result(hit_id, score)
    return results


class TestSelectionLogicRegression(unittest.TestCase):
    def test_self_only_search_space_returns_empty_results(self):
        input_id = "10100001"
        query_id = 10100001001

        query_info_list = [QueryInfo(query_id, 0, 42)]
        results_per_query = [build_query_results(query_id, [])]

        selected = selection_logic(input_id, query_info_list, results_per_query, n=5)

        self.assertEqual(selected.get_result(), [])

    def test_empty_query_bucket_returns_partial_results_without_crash(self):
        input_id = "10100001"
        query_id_1 = 10100001001
        query_id_2 = 10100001002

        query_info_list = [
            QueryInfo(query_id_1, 0, 30),
            QueryInfo(query_id_2, 1, 20),
        ]
        results_per_query = [
            build_query_results(query_id_1, []),
            build_query_results(query_id_2, [("20200002001", 0.8)]),
        ]

        selected = selection_logic(input_id, query_info_list, results_per_query, n=3)

        self.assertEqual(selected.get_result(), [("20200002", 0.8)])

    def test_many_subentries_with_empty_and_missing_query_buckets(self):
        input_id = "11100001"
        query_id_1 = 11100001001
        query_id_2 = 11100001002
        query_id_3 = 11100001003
        query_id_4 = 11100001004  # Missing in results_per_query

        query_info_list = [
            QueryInfo(query_id_1, 0, 20),
            QueryInfo(query_id_2, 1, 15),
            QueryInfo(query_id_3, 2, 10),
            QueryInfo(query_id_4, 3, 8),
        ]
        results_per_query = [
            build_query_results(
                query_id_1,
                [("21000001001", 0.9), ("22000002001", 0.3)],
            ),
            build_query_results(query_id_2, []),
            build_query_results(
                query_id_3,
                [("22000002002", 0.8), ("23000003001", 0.7)],
            ),
        ]

        selected = selection_logic(input_id, query_info_list, results_per_query, n=4)

        self.assertEqual(
            selected.get_result(),
            [("21000001", 0.9), ("22000002", 0.8), ("23000003", 0.7)],
        )


if __name__ == "__main__":
    unittest.main()
