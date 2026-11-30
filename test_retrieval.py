"""Check multi-caption ownership and adapter behavior on tiny exact fixtures."""

import unittest

import torch
from torch.nn import functional as F

from retrieval import RetrievalAdapters, bootstrap_delta, evaluate, training_loss


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.images = torch.eye(3)
        self.captions = self.images.unsqueeze(1).repeat(1, 5, 1)

    def test_five_positives_per_image_and_unequal_gallery_sizes(self):
        scores, grouped_hits = evaluate(self.images, self.captions)
        self.assertEqual(scores["mean_recall"], 1.0)
        self.assertEqual(tuple(grouped_hits.shape), (3, 2))
        self.assertTrue(grouped_hits.eq(1).all())
        shuffled, _ = evaluate(self.images, self.captions.roll(1, dims=0))
        self.assertEqual(shuffled["image_to_text"]["1"], 0.0)
        self.assertEqual(shuffled["text_to_image"]["1"], 0.0)

    def test_identity_initialization_and_gradient(self):
        model = RetrievalAdapters(3, 2)
        self.assertTrue(torch.equal(model.image(self.images), self.images))
        self.assertTrue(torch.equal(model.text(self.captions), self.captions))
        loss = training_loss(model.image(self.images), model.text(self.captions), 0.5)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.image.up.weight.grad).all())
        self.assertTrue(torch.isfinite(model.text.up.weight.grad).all())

    def test_correct_matches_have_lower_loss(self):
        captions = F.normalize(self.captions + 0.02, dim=-1)
        matched = training_loss(self.images, captions, 0.5)
        shifted = training_loss(self.images, captions.roll(1, dims=0), 0.5)
        self.assertLess(matched, shifted)

    def test_equal_predictions_have_zero_paired_delta(self):
        _, hits = evaluate(self.images, self.captions)
        for value in bootstrap_delta(hits, hits, seed=42, draws=20).values():
            self.assertEqual(value, {"delta": 0.0, "ci95": [0.0, 0.0]})


if __name__ == "__main__":
    unittest.main()
