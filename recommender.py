"""
EATlaas AI Dish Recommender
---------------------------
A small, dependency-free recommendation demo built for the
Elements of AI: Building AI final project.

It combines two ideas from the course:
  * TF-IDF text representation (Chapter 3, Working with text)
  * Cosine similarity / nearest neighbours (Chapter 3)

A user describes what they feel like eating in plain words, e.g.
"spicy grilled food" or "sweet chocolate cake", optionally with a
budget, and the system ranks dishes from the menu by similarity.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Dish:
    name: str
    restaurant: str
    cuisine: str
    description: str
    tags: str
    price_pkr: int

    @property
    def document(self) -> str:
        return f"{self.name} {self.cuisine} {self.description} {self.tags}"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def load_menu(path: Path) -> list[Dish]:
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Dish(
                name=row["name"],
                restaurant=row["restaurant"],
                cuisine=row["cuisine"],
                description=row["description"],
                tags=row["tags"],
                price_pkr=int(row["price_pkr"]),
            )
            for row in csv.DictReader(f)
        ]


class TfidfRecommender:
    """TF-IDF + cosine similarity recommender, implemented from scratch."""

    def __init__(self, dishes: list[Dish]) -> None:
        self.dishes = dishes
        documents = [tokenize(d.document) for d in dishes]
        self.vocabulary = sorted({word for doc in documents for word in doc})
        n_docs = len(documents)
        doc_frequency = Counter(word for doc in documents for word in set(doc))
        # Smoothed inverse document frequency, as in the course material.
        self.idf = {
            word: math.log((1 + n_docs) / (1 + doc_frequency[word])) + 1.0
            for word in self.vocabulary
        }
        self.vectors = [self._vectorize(doc) for doc in documents]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            word: (count / len(tokens)) * self.idf.get(word, 0.0)
            for word, count in counts.items()
            if word in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0:
            return {}
        return {word: value / norm for word, value in vector.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        # Vectors are L2-normalised, so cosine similarity is the dot product.
        smaller, larger = (a, b) if len(a) <= len(b) else (b, a)
        return sum(value * larger.get(word, 0.0) for word, value in smaller.items())

    def recommend(
        self, query: str, budget_pkr: int | None = None, top_n: int = 5
    ) -> list[tuple[Dish, float]]:
        query_vector = self._vectorize(tokenize(query))
        scored = [
            (dish, self._cosine(query_vector, vector))
            for dish, vector in zip(self.dishes, self.vectors)
            if budget_pkr is None or dish.price_pkr <= budget_pkr
        ]
        scored = [(dish, score) for dish, score in scored if score > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Recommend dishes by taste description.")
    parser.add_argument("query", help='e.g. "spicy grilled lamb" or "sweet chocolate"')
    parser.add_argument("--budget", type=int, default=None, help="Maximum price in PKR")
    parser.add_argument("--top", type=int, default=5, help="How many dishes to show")
    parser.add_argument(
        "--menu",
        type=Path,
        default=Path(__file__).parent / "data" / "menu.csv",
        help="Path to the menu CSV file",
    )
    args = parser.parse_args()

    recommender = TfidfRecommender(load_menu(args.menu))
    results = recommender.recommend(args.query, budget_pkr=args.budget, top_n=args.top)

    if not results:
        print("No matching dishes found. Try different words or a higher budget.")
        return

    print(f'Top recommendations for "{args.query}":\n')
    for rank, (dish, score) in enumerate(results, start=1):
        print(f"{rank}. {dish.name} - {dish.restaurant} ({dish.cuisine})")
        print(f"   Rs. {dish.price_pkr:,} | match score: {score:.3f}")
        print(f"   {dish.description}\n")


if __name__ == "__main__":
    main()
