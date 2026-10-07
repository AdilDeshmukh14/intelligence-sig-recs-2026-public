"""Synthetic checks: never use final test labels for development."""
import unittest
import numpy as np
import pandas as pd
import torch
from run_ctr import (NUMERIC, CATEGORICAL, Preprocessor, NeuralCTR,
                     seed_everything, probabilities, score, choose_threshold)


def sample_frame():
    frame = pd.DataFrame({c: [1., np.nan, -2., 4.] for c in NUMERIC})
    for c in CATEGORICAL:
        frame[c] = pd.Series(['common', 'common', None, 'rare'], dtype='string')
    frame['label'] = [0, 1, 0, 1]
    return frame


class CTRChecks(unittest.TestCase):
    def test_preprocessing_and_unknowns(self):
        train = sample_frame()
        preparation = Preprocessor().fit(train)
        before = preparation.export()
        validation = train.copy()
        validation.loc[0, NUMERIC] = 1e8
        validation.loc[0, CATEGORICAL] = 'unseen'
        numeric, categorical, target = preparation.transform(validation)
        self.assertEqual(tuple(numeric.shape), (4, 26))
        self.assertEqual(tuple(categorical.shape), (4, 26))
        self.assertEqual(tuple(target.shape), (4,))
        self.assertTrue(torch.isfinite(numeric).all())
        self.assertTrue((categorical[0] == 1).all())
        self.assertTrue((categorical[2] == 0).all())
        self.assertTrue((categorical[3] == 1).all())
        self.assertTrue((numeric[1, 13:] == 1).all())
        self.assertEqual(before, preparation.export())
        self.assertNotIn('unseen', preparation.vocabularies[0])

    def test_forward_gradients_and_seed(self):
        frame = sample_frame()
        preparation = Preprocessor().fit(frame)
        numeric, categorical, target = preparation.transform(frame)
        seed_everything(2026)
        model = NeuralCTR([3]*26, 4, [8, 4], .2, .5)
        logits = model(numeric, categorical)
        self.assertEqual(tuple(logits.shape), (4,))
        torch.nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        first = probabilities(model, (numeric, categorical, target))
        seed_everything(2026)
        other = NeuralCTR([3]*26, 4, [8, 4], .2, .5)
        np.testing.assert_array_equal(first, probabilities(other, (numeric, categorical, target)))
        np.testing.assert_array_equal(first, probabilities(model, (numeric, categorical, target)))

    def test_training_learns_tiny_problem(self):
        seed_everything(2026)
        numeric = torch.zeros(32, 26)
        target = torch.tensor([0.]*16 + [1.]*16)
        numeric[:, 0] = target*2-1
        categorical = torch.zeros(32, 26, dtype=torch.long)
        model = NeuralCTR([2]*26, 2, [8], 0., .5)
        optimizer = torch.optim.Adam(model.parameters(), lr=.03)
        initial = torch.nn.functional.binary_cross_entropy_with_logits(model(numeric, categorical), target).item()
        for _ in range(50):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(numeric, categorical), target)
            loss.backward()
            optimizer.step()
        final = torch.nn.functional.binary_cross_entropy_with_logits(model(numeric, categorical), target).item()
        self.assertLess(final, initial*.2)

    def test_metrics_known_answers_and_threshold(self):
        labels = np.array([0, 0, 1, 1])
        perfect = score(labels, np.array([.1, .2, .8, .9]))
        for metric in ['roc_auc', 'pr_auc_ap', 'accuracy', 'f1', 'precision', 'recall']:
            self.assertAlmostEqual(perfect[metric], 1.)
        self.assertAlmostEqual(perfect['log_loss'], -np.log([.9,.8,.8,.9]).mean())
        constant = score(labels, np.full(4, .5), .6)
        self.assertEqual(constant['roc_auc'], .5)
        self.assertEqual(constant['pr_auc_ap'], .5)
        self.assertEqual(constant['f1'], 0.)
        self.assertEqual(choose_threshold(labels, np.array([.01,.02,.10,.20])), .03)


if __name__ == '__main__':
    unittest.main()
