import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from matching import (clean_title, image_features, split_components, cosine_blocks,
                      fusion_blocks, evaluate_blocks, matching_metrics)


class MatchingTests(unittest.TestCase):
    def test_title_and_training_only_vocabulary(self):
        self.assertEqual(clean_title('  CAFÉ  Test  '), 'café test')
        vectorizer = TfidfVectorizer().fit(['red shoe', 'blue shoe'])
        self.assertEqual(vectorizer.transform(['heldoutword']).nnz, 0)
        self.assertNotIn('heldoutword', vectorizer.vocabulary_)

    def test_image_shapes_and_finite(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'test.png'
            Image.new('RGB', (50, 70), (0, 0, 0)).save(p)
            result = image_features(p)
            self.assertEqual([len(x) for x in result[:3]], [48, 96, 159])
            for x in result[:3]:
                self.assertTrue(np.isfinite(x).all())
                self.assertAlmostEqual(float(np.linalg.norm(x)), 1., places=5)
            self.assertEqual(result[4], (50, 70))
            np.testing.assert_array_equal(result[2], image_features(p)[2])

    def test_split_isolation_and_seed(self):
        frame = pd.DataFrame({'label_group': list(range(20)) * 2,
                              'title': [f'product {i}' for i in range(20)] * 2})
        hashes = [f'hash{i}' for i in range(40)]
        hashes[1] = hashes[0]  # Different labels connected by a duplicate image.
        splits = split_components(frame, hashes)
        repeat = split_components(frame, hashes)
        self.assertEqual(sorted(np.concatenate(list(splits.values())).tolist()), list(range(40)))
        for name, ix in splits.items():
            np.testing.assert_array_equal(ix, repeat[name])
            for other, jx in splits.items():
                if name != other:
                    self.assertFalse(set(frame.iloc[ix].label_group) & set(frame.iloc[jx].label_group))
                    self.assertFalse(set(np.array(hashes)[ix]) & set(np.array(hashes)[jx]))

    def test_known_metrics(self):
        truth = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
        self.assertEqual(matching_metrics(truth, truth), 1.)
        self.assertAlmostEqual(matching_metrics(np.eye(3, dtype=bool), truth), 7 / 9)
        scores = truth.astype(float)
        rows, predictions, errors, _ = evaluate_blocks(iter([(0, scores)]), [0, 0, 1], [.5], .5)
        self.assertEqual(rows[0]['matching_f1'], 1.)
        self.assertEqual(rows[0]['pair_precision'], 1.)
        self.assertEqual(rows[0]['pair_recall'], 1.)
        self.assertEqual(predictions, [[0, 1], [0, 1], [2]])
        self.assertEqual(errors['fp'], [])

    def test_blockwise_matches_full_and_threshold(self):
        features = np.array([[1., 0], [.8, .6], [0., 1]], dtype=np.float32)
        dense = np.concatenate([s for _, s in cosine_blocks(features, 2)])
        sparse = np.concatenate([s for _, s in cosine_blocks(csr_matrix(features), 2)])
        np.testing.assert_allclose(dense, features @ features.T)
        np.testing.assert_allclose(sparse, dense, atol=1e-6)
        rows, _, _, _ = evaluate_blocks(cosine_blocks(features, 2), [0, 0, 1], [.5, .9])
        self.assertGreater(rows[0]['pair_recall'], rows[1]['pair_recall'])
        self.assertEqual(rows[1]['pair_precision'], 0.)

    def test_fusion_and_hash_override(self):
        features = np.eye(3, dtype=np.float32)
        score = np.concatenate([s for _, s in fusion_blocks(csr_matrix(features), features, ['x', 'x', ''], .75, True, 2)])
        self.assertEqual(score[0, 1], 1.)
        self.assertEqual(score[0, 2], 0.)
        score = np.concatenate([s for _, s in fusion_blocks(csr_matrix(features), features, ['', '', ''], .5, True)])
        self.assertEqual(score[0, 1], 0.)


if __name__ == '__main__':
    unittest.main()
