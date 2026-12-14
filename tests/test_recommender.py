import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recommender import TfidfRecommender, load_menu

MENU = Path(__file__).resolve().parents[1] / "data" / "menu.csv"


class TestRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recommender = TfidfRecommender(load_menu(MENU))

    def test_chocolate_query_ranks_chocolate_dishes_first(self):
        results = self.recommender.recommend("sweet chocolate cake", top_n=3)
        self.assertTrue(results)
        self.assertIn("chocolate", results[0][0].document.lower())

    def test_budget_filter_is_respected(self):
        results = self.recommender.recommend("sweet cake", budget_pkr=500, top_n=10)
        self.assertTrue(all(dish.price_pkr <= 500 for dish, _ in results))

    def test_scores_are_sorted_and_positive(self):
        results = self.recommender.recommend("grilled spicy meat", top_n=5)
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(score > 0 for score in scores))

    def test_unknown_words_return_no_results(self):
        self.assertEqual(self.recommender.recommend("xylophone quantum zebra"), [])


if __name__ == "__main__":
    unittest.main()
