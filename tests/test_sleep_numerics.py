"""Optional synthetic CPU numerical checks; never load datasets or LLM weights."""
import importlib.util
import json
import unittest


class SleepNumerics(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy not installed')
    def test_log_power_floor_and_label_mapping(self):
        from lbcl.sleep_prepare import log_psd_text, LABEL_MAP
        self.assertEqual(json.loads(log_psd_text([0., 1., 10., 100., 1e-13])), [-12., 0., 1., 2., -12.])
        self.assertEqual(LABEL_MAP, (1, 2, 3, 3, 0, 4))
        with self.assertRaises(ValueError):
            log_psd_text([-1.])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch not installed')
    def test_cached_qr_matches_uncached_loss_and_gradients(self):
        import torch
        from torch import nn
        from lbcl.sleep_core import CachedLinear
        torch.manual_seed(7)
        base = nn.Linear(12, 6)
        module = CachedLinear(base, rank=3, alpha=12)
        x = torch.randn(2, 12)
        original = base(x).detach()
        module.add_subject()
        torch.testing.assert_close(module(x), original, atol=0, rtol=0)
        module.add_subject()
        current = module.adapters[-1]
        current_u = torch.linalg.qr(current.A.T.float(), mode='reduced')[0]
        old_u = torch.linalg.qr(module.adapters[0].A.T.float(), mode='reduced')[0].detach()
        reference = (old_u.T @ current_u).square().sum()
        cached = module.orthogonal_penalty()
        torch.testing.assert_close(cached, reference, atol=0, rtol=0)
        expected, = torch.autograd.grad(reference, current.A, retain_graph=True)
        actual, = torch.autograd.grad(cached, current.A)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertFalse(module.adapters[0].A.requires_grad)


if __name__ == '__main__':
    unittest.main()
