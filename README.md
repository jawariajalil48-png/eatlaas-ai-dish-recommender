# EATlaas AI Dish Recommender

**Building AI (Elements of AI, Part 2) — Final Project by Jawaria Jalil**

A working Python demo that recommends dishes from a restaurant menu based on
what you feel like eating, described in your own words.

```bash
python3 recommender.py "spicy grilled food" --budget 2000
python3 recommender.py "sweet chocolate cake"
```

Example output:

```text
Top recommendations for "sweet chocolate cake":

1. Chocolate Fudge Cake - Emanora Bakes (Bakery)
   Rs. 2,499 | match score: 0.722
   Dense chocolate layer cake with fudge frosting
```

## Summary

EATlaas AI Dish Recommender is a content-based recommendation system for
EATlaas, a restaurant discovery, ordering, and table-reservation platform for
Islamabad that I built as a university project. Instead of scrolling through
every restaurant and dish, a user types a craving such as "smoky grilled
lamb" or "sweet creamy dessert", optionally sets a budget in rupees, and
receives a ranked shortlist of dishes that match their taste.

## Background

Choosing food sounds easy until a platform lists 10 restaurants and
bakeries with 50 dishes. During my EATlaas project, the most common feedback
was that people know their mood ("something spicy", "a light dessert",
"comfort food") but not the exact dish name. Keyword search fails here:
searching "spicy" only finds dishes whose name contains the word. A
recommendation system that understands descriptions and tags solves this,
and it is exactly the kind of practical AI the Building AI course teaches.

My personal motivation is direct: I built EATlaas, I know its menu data,
and a recommender is the feature its users asked for most.

## How is it used

- **Who:** Hungry customers browsing EATlaas on web or mobile.
- **How:** The user types a craving in plain words, optionally adds a
  maximum budget, and gets the top matching dishes with restaurant, price,
  and a match score. They can then order the dish or reserve a table.
- **Where it fits:** As a "What are you craving?" search box on the EATlaas
  homepage, and later as personalised suggestions based on past orders.

Try the demo:

```bash
git clone <this-repository>
cd eatlaas-ai-dish-recommender
python3 recommender.py "comfort noodles soup"
python3 recommender.py "sweet pastry" --budget 600 --top 3
python3 -m unittest discover -s tests -v
```

No external libraries are needed — only Python 3.10+.

## Data sources and AI methods

**Data:** `data/menu.csv` contains a sample menu inspired by the real
EATlaas platform: dish name, restaurant, cuisine, a short description,
taste tags, and price in PKR. In production this would be replaced by the
live EATlaas catalogue (50 dishes across 7 restaurants and 3 bakeries),
which already exists in structured form.

**AI methods (from the Building AI course):**

1. **TF-IDF text representation** (Chapter 3, *Working with text*) — each
   dish description is converted into a TF-IDF vector, so distinctive words
   like "saffron" or "fudge" count more than common words.
2. **Cosine similarity / nearest neighbours** (Chapter 3) — the user's
   craving is vectorised the same way, and dishes are ranked by cosine
   similarity to it. The top results are effectively the nearest neighbours
   of the craving in taste space.
3. **Constraint filtering** — a budget limit filters out dishes above the
   user's price before ranking, a simple form of the optimisation thinking
   from Chapter 1.

Everything is implemented from scratch in `recommender.py` (about 120 lines)
so the method is transparent and easy to explain — no black-box library.

## Challenges

- **Cold start:** New users have no order history, so the system starts from
  their typed craving instead of past behaviour.
- **Vocabulary mismatch:** Users write "mithaas" or "chatpata" while menus
  say "sweet" and "tangy". A synonym/Urdu-English tag dictionary is needed.
- **Small data:** 50 dishes is tiny for machine learning. TF-IDF works well
  at this scale, but collaborative filtering would need many real orders.
- **Bias:** Popular dishes could dominate recommendations, hiding new
  restaurants. Fairness caps per restaurant would help.
- **Privacy:** Personalisation must use order history only with consent and
  store it securely.

## What next

1. Connect the recommender to the live EATlaas catalogue via an API.
2. Add user taste profiles from past orders (collaborative filtering).
3. Add Urdu/Roman-Urdu craving words and synonyms.
4. A/B test recommendations against plain search on the real site.
5. Explore a small neural network ranker once enough order data exists
   (Chapter 4 of the course).

## Project structure

```text
.
├── recommender.py          # TF-IDF recommender + command-line interface
├── data/
│   └── menu.csv            # Sample EATlaas-style menu data
├── tests/
│   └── test_recommender.py # Unit tests
└── README.md
```

## Acknowledgments

Built as the final project for **Building AI**, part of the Elements of AI
course series by the University of Helsinki and MinnaLearn. The TF-IDF and
nearest-neighbour methods are based on Chapter 3 of the course. EATlaas is
my own university e-commerce project; dish and restaurant names in the
sample data are taken from it.

## Author

**Jawaria Jalil** — Computer Science student, COMSATS University Islamabad.
