import unittest
import numpy as np
import torch
from data import generate, simulate, noisy_training, smooth_training, metric, PARAMETERS
from model import rk4_step, NeuralODE, DiscreteGRU


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026); torch.set_num_threads(2)

    def test_rk4_accuracy(self):
        def harmonic(z, b):
            return torch.stack([z[:,1], -z[:,0]], dim=-1)
        state = torch.tensor([[1., 0.]], dtype=torch.float64)
        for _ in range(20):
            state = rk4_step(harmonic, state, None, .1)
        np.testing.assert_allclose(state.numpy()[0], [np.cos(2), -np.sin(2)], atol=2e-6)

    def test_gradient_and_conditioning(self):
        model = NeuralODE().double()
        z = torch.tensor([[.7, .2]], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([[.3]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x,p: model(x,p,2,.1), (z,b)))
        model(z,b,2,.1).square().sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(float(b.grad.abs().sum()), 0.)
        self.assertGreater(float((model(z,b,2,.1)-model(z,b+.5,2,.1)).abs().max().detach()), 0.)

    def test_parameter_and_time_isolation(self):
        data = generate()
        for a,b in [('train','test'),('train','validation'),('validation','test')]:
            self.assertFalse(set(PARAMETERS[a]) & set(PARAMETERS[b]))
        self.assertEqual(data['train']['states'].shape, (40,61,2))
        self.assertEqual(data['validation']['states'].shape, (16,61,2))
        self.assertEqual(data['test']['states'].shape, (24,181,2))
        self.assertEqual(data['train']['times'][-1], 6.)
        self.assertEqual(data['test']['times'][-1], 18.)

    def test_physical_reference_energy(self):
        states = simulate([1.8,.3], .3, np.linspace(0,6,61))
        energy = .5*states[:,1]**2 + 1-np.cos(states[:,0])
        self.assertLessEqual(float(np.diff(energy).max()), 1e-8)
        self.assertLess(energy[-1], energy[0])

    def test_rollout_shapes_and_metrics(self):
        z = torch.tensor([[1.,0.],[-1.,.2]])
        b = torch.tensor([[.2],[.8]])
        for constructor in [NeuralODE, DiscreteGRU]:
            model = constructor()
            out = model(z,b,8,.1)
            self.assertEqual(tuple(out.shape),(2,9,2))
            torch.testing.assert_close(out[:,0],z)
            torch.testing.assert_close(out,model(z,b,8,.1))
            out.sum().backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
        m = metric(np.array([[3.,4.]]),np.zeros((1,2)))
        self.assertAlmostEqual(m['rmse'],np.sqrt(12.5))
        self.assertEqual(m['angle_rmse'],3.); self.assertEqual(m['velocity_rmse'],4.)
        with self.assertRaises(ValueError): metric(np.empty((0,2)),np.empty((0,2)))

    def test_noise_reproducibility_and_smoothing(self):
        clean = generate()['train']['states']; original=clean.copy()
        noisy = noisy_training(clean)
        np.testing.assert_array_equal(noisy,noisy_training(clean))
        np.testing.assert_array_equal(clean,original)
        smooth = smooth_training(noisy)
        self.assertEqual(smooth.shape,clean.shape)
        self.assertLess(metric(smooth,clean)['rmse'],metric(noisy,clean)['rmse'])

    def test_tiny_training_reduces_loss(self):
        states = torch.tensor(simulate([1.,.2],.3,np.arange(11)*.1),dtype=torch.float32)[None]
        damping = torch.tensor([[.3]])
        model = NeuralODE(); optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        initial = (model(states[:,0],damping,10,.1)-states).square().mean().item()
        for _ in range(40):
            optimizer.zero_grad()
            loss=(model(states[:,0],damping,10,.1)-states).square().mean()
            loss.backward(); optimizer.step()
        self.assertLess(loss.item(),initial*.2)


if __name__ == '__main__': unittest.main()
