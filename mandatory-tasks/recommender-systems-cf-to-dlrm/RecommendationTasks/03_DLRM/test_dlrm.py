"""Synthetic DLRM checks, with no access to held-out real-data labels."""
import unittest
import numpy as np
import torch
from run_dlrm import DLRM, DotInteraction, seed_everything, probabilities


class DLRMChecks(unittest.TestCase):
    def test_exact_pairwise_dots(self):
        features=torch.tensor([[[1.,2.],[3.,4.],[-1.,2.]]])
        layer=DotInteraction(3)
        # Lower triangle: (1,0)=11; (2,0)=3; (2,1)=5.
        torch.testing.assert_close(layer(features),torch.tensor([[11.,3.,5.]]))
        self.assertTrue(torch.all(layer.rows>layer.columns))
        self.assertEqual(DotInteraction(27).rows.numel(),351)
        for seed in (1,2):
            torch.manual_seed(seed)
            values=torch.randn(2,4,3)
            explicit=torch.stack([sum(values[:,i,k]*values[:,j,k] for k in range(3))
                                  for i in range(4) for j in range(i)],dim=1)
            torch.testing.assert_close(DotInteraction(4)(values),explicit)

    def test_interaction_backward(self):
        values=torch.randn(2,3,2,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(DotInteraction(3), (values,), eps=1e-6, atol=1e-5))

    def test_shapes_skip_path_and_determinism(self):
        seed_everything(2026)
        numeric=torch.randn(5,26)
        categorical=torch.zeros(5,26,dtype=torch.long)
        for dimension in (4,8):
            for mode in ('dot','concat'):
                seed_everything(2026)
                model=DLRM([3]*26,dimension,mode,.1)
                combined=model.combined_features(numeric,categorical)
                expected=dimension+351 if mode=='dot' else dimension*27
                self.assertEqual(tuple(combined.shape),(5,expected))
                torch.testing.assert_close(combined[:,:dimension],model.bottom_mlp(numeric))
                logits=model(numeric,categorical)
                self.assertEqual(tuple(logits.shape),(5,))
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor([0.,1.,0.,1.,0.]))
                loss.backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                seed_everything(2026)
                other=DLRM([3]*26,dimension,mode,.1)
                torch.testing.assert_close(model(numeric,categorical),other(numeric,categorical),rtol=0,atol=0)

    def test_tiny_training(self):
        seed_everything(2026)
        numeric=torch.zeros(32,26)
        labels=torch.tensor([0.]*16+[1.]*16)
        numeric[:,0]=labels*2-1
        categorical=torch.zeros(32,26,dtype=torch.long)
        categorical[:,0]=labels.long()
        model=DLRM([2]*26,4,'dot',.5)
        optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        initial=torch.nn.functional.binary_cross_entropy_with_logits(model(numeric,categorical),labels).item()
        for _ in range(60):
            optimizer.zero_grad()
            loss=torch.nn.functional.binary_cross_entropy_with_logits(model(numeric,categorical),labels)
            loss.backward()
            optimizer.step()
        final=torch.nn.functional.binary_cross_entropy_with_logits(model(numeric,categorical),labels).item()
        self.assertLess(final,initial*.2)
        self.assertTrue(np.isfinite(probabilities(model,(numeric,categorical,labels))).all())

    def test_ablation_shared_initialization(self):
        seed_everything(2026)
        dot=DLRM([3]*26,4,'dot',.1)
        seed_everything(2026)
        concat=DLRM([3]*26,4,'concat',.1)
        for left,right in zip(list(dot.bottom_mlp.parameters())+list(dot.embeddings.parameters()),
                              list(concat.bottom_mlp.parameters())+list(concat.embeddings.parameters())):
            torch.testing.assert_close(left,right,rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
