"""Small mathematical checks, using synthetic data only (never the final test set)."""
import unittest
import numpy as np
from run_cf import MatrixFactorization, UserNeighbors, split_validation, pair_keys, id_maps, encode


class MathematicalChecks(unittest.TestCase):
    def test_gradients_with_repeated_ids(self):
        model = MatrixFactorization(2, 3, 2, 3.0, 1)
        u, i, r = np.array([0, 0, 1]), np.array([1, 2, 1]), np.array([4., 2., 3.])
        _, row_gradients = model.batch_loss_and_gradients(u, i, r, 0.03)
        for parameter, row_gradient, ids in zip(model.parameters(), row_gradients, (u, i, u, i)):
            analytical = np.zeros_like(parameter)
            np.add.at(analytical, ids, row_gradient)
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + 1e-6
                plus = model.batch_loss_and_gradients(u, i, r, 0.03)[0]
                parameter[index] = original - 1e-6
                minus = model.batch_loss_and_gradients(u, i, r, 0.03)[0]
                parameter[index] = original
                self.assertAlmostEqual(analytical[index], (plus-minus)/2e-6, places=7)
        old = [p.copy() for p in model.parameters()]
        model.sgd_update(u, i, row_gradients, 0.1)
        for before, after, gradient, ids in zip(old, model.parameters(), row_gradients, (u,i,u,i)):
            expected = before.copy()
            for index, value in zip(ids, gradient):
                expected[index] -= 0.1 * value
            np.testing.assert_allclose(after, expected)

    def test_training_walkthrough(self):
        model = MatrixFactorization(1, 1, 1, 3., 0)
        model.user_embedding[:] = .2
        model.item_embedding[:] = .5
        u, i, r = np.array([0]), np.array([0]), np.array([4.])
        loss, gradients = model.batch_loss_and_gradients(u, i, r, 0.)
        self.assertAlmostEqual(loss, .405)
        model.sgd_update(u, i, gradients, .1)
        self.assertAlmostEqual(model.predict(u, i)[0], 3.30691)

    def test_neighbors_and_fallback(self):
        # User 0 mean 3: [2,-2]. User 1 mean 3: [1,-1,0]. Similarity=1.
        u=np.array([0,0,1,1,1]); i=np.array([0,1,0,1,2]); r=np.array([5.,1.,4.,2.,3.])
        model=UserNeighbors((u,i,r),2,3,min_common=2)
        self.assertAlmostEqual(model.similarity[0,1],1.)
        prediction, fallback=model.predict(np.array([0,0,-1]),np.array([2,-1,2]),20)
        np.testing.assert_allclose(prediction,[3.,3.,3.])
        np.testing.assert_array_equal(fallback,[False,True,True])
        strict=UserNeighbors((u,i,r),2,3,min_common=3)
        self.assertTrue(strict.predict(np.array([0]),np.array([2]),20)[1][0])

    def test_unknown_mf_ids(self):
        model=MatrixFactorization(1,1,2,3.,0)
        model.user_bias[0]=.2; model.item_bias[0]=.3
        np.testing.assert_allclose(model.predict(np.array([-1,0,-1]),np.array([0,-1,-1])),[3.3,3.2,3.])

    def test_split_and_train_only_mapping(self):
        rows=np.array([[u,i,3,1] for u in (1,2) for i in range(1,21)])
        train,val=split_validation(rows,2026)
        same_train,same_val=split_validation(rows,2026)
        np.testing.assert_array_equal(train,same_train)
        np.testing.assert_array_equal(val,same_val)
        self.assertEqual(len(val),4)
        self.assertFalse(pair_keys(train)&pair_keys(val))
        users,items=id_maps(train)
        unseen=encode(np.array([[100,100,4,1]]),users,items)
        self.assertEqual(unseen[0][0],-1)
        self.assertEqual(unseen[1][0],-1)


if __name__ == '__main__':
    unittest.main()
