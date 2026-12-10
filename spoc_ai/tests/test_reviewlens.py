import unittest

import pandas as pd

from reviewlens import (
    extract_topics,
    prepare_reviews,
    run_sentiment_analysis,
    sentiment_category,
)


class PrepareReviewsTests(unittest.TestCase):
    def test_strips_and_ignores_empty_reviews(self):
        frame = pd.DataFrame({"review": ["  Useful product  ", "", None]})

        cleaned, empty_count = prepare_reviews(frame)

        self.assertEqual(cleaned["review"].tolist(), ["Useful product"])
        self.assertEqual(empty_count, 2)

    def test_requires_review_column(self):
        with self.assertRaisesRegex(ValueError, "column"):
            prepare_reviews(pd.DataFrame({"comment": ["Good"]}))

    def test_rejects_all_empty_reviews(self):
        with self.assertRaisesRegex(ValueError, "No non-empty reviews"):
            prepare_reviews(pd.DataFrame({"review": [" ", None]}))

    def test_rejects_more_than_the_supported_limit(self):
        frame = pd.DataFrame({"review": ["review"] * 1001})

        with self.assertRaisesRegex(ValueError, "limit is 1000"):
            prepare_reviews(frame)


class SentimentCategoryTests(unittest.TestCase):
    def test_maps_five_star_labels_to_three_categories(self):
        self.assertEqual(sentiment_category("1 star"), "negative")
        self.assertEqual(sentiment_category("3 stars"), "neutral")
        self.assertEqual(sentiment_category("5 stars"), "positive")
        self.assertEqual(sentiment_category("LABEL_0"), "negative")
        self.assertEqual(sentiment_category("LABEL_4"), "positive")

    def test_rejects_unknown_model_labels(self):
        with self.assertRaisesRegex(ValueError, "Unexpected sentiment label"):
            sentiment_category("unknown")

    def test_runs_classifier_and_returns_mapped_predictions(self):
        class FakeClassifier:
            def __call__(self, reviews, **kwargs):
                self.reviews = reviews
                self.kwargs = kwargs
                return [{"label": "5 stars", "score": 0.91}]

        classifier = FakeClassifier()
        results = run_sentiment_analysis(classifier, ["Très bon produit"])

        self.assertEqual(results[0]["sentiment"], "positive")
        self.assertEqual(results[0]["rating"], "5 stars")
        self.assertEqual(results[0]["confidence"], 0.91)
        self.assertEqual(classifier.reviews, ["Très bon produit"])
        self.assertTrue(classifier.kwargs["truncation"])


class TopicExtractionTests(unittest.TestCase):
    def test_extracts_topics_and_assignments_for_a_small_review_set(self):
        reviews = [
            "Fast delivery and careful packaging",
            "Late delivery and damaged packaging",
            "Helpful customer support answered quickly",
            "Customer support ignored my messages",
        ]

        topics, assignments = extract_topics(reviews, max_topics=2)

        self.assertEqual(len(topics), 2)
        self.assertEqual(len(assignments), len(reviews))
        self.assertTrue(all(0 <= topic_id < 2 for topic_id in assignments))

    def test_skips_topics_for_too_few_reviews(self):
        topics, assignments = extract_topics(["One review", "Another review"])

        self.assertEqual(topics, [])
        self.assertEqual(assignments, [None, None])


if __name__ == "__main__":
    unittest.main()
