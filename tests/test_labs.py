import unittest
import numpy as np
from labs.foundations import train_xor
from labs.optimization import layer_norm, dropout, optimize_quadratic
from labs.sequences import rnn_forward, lstm_forward
from labs.attention import scaled_attention, multihead_self_attention
from labs.generative import linear_beta_schedule, q_sample, gaussian_kl
from labs.reinforcement import train_line_world
from labs.efficiency import lora_weight, symmetric_int8, dequantize, distillation_kl


class TestLabs(unittest.TestCase):
    def test_xor(self):
        loss, prediction = train_xor()
        self.assertLess(loss[-1], loss[0] * 0.15)
        np.testing.assert_array_equal((prediction.ravel() > .5).astype(int), [0, 1, 1, 0])

    def test_layer_norm(self):
        x = layer_norm([[1, 2, 3], [5, 8, 2]])
        np.testing.assert_allclose(x.mean(axis=-1), 0, atol=1e-10)
        np.testing.assert_allclose(x.var(axis=-1), 1, atol=2e-5)

    def test_dropout(self):
        rng = np.random.default_rng(5); x = np.ones(10000)
        np.testing.assert_array_equal(dropout(x, .3, rng, training=False), x)
        self.assertAlmostEqual(float(dropout(x, .3, rng).mean()), 1, delta=.04)

    def test_adam(self):
        x, loss = optimize_quadratic()
        self.assertLess(loss[-1], 1e-4)
        np.testing.assert_allclose(x, [1, 2], atol=.02)

    def test_sequences(self):
        seq = np.ones((3, 2)); h = rnn_forward(seq, np.ones((2, 4)), np.zeros((4, 4)), np.zeros(4))
        self.assertEqual(h.shape, (3, 4)); self.assertTrue((np.abs(h) <= 1).all())
        h, c = lstm_forward(seq, np.zeros((6, 16)), np.zeros(16), 4)
        np.testing.assert_array_equal(h, np.zeros((3, 4))); self.assertEqual(c.shape, (3, 4))

    def test_causal_attention(self):
        tokens = np.eye(3); out, w = scaled_attention(tokens, tokens, tokens, True)
        self.assertEqual(out.shape, (3, 3)); np.testing.assert_allclose(w.sum(axis=1), 1)
        np.testing.assert_array_equal(np.triu(w, 1), np.zeros((3, 3)))
        np.testing.assert_array_equal(out[0], tokens[0])

    def test_multihead_attention(self):
        x = np.eye(4); self.assertEqual(multihead_self_attention(x,x,x,x,x,2).shape, (4,4))

    def test_diffusion(self):
        _, a = linear_beta_schedule()
        self.assertTrue((np.diff(a) < 0).all())
        x = np.ones(3); np.testing.assert_allclose(q_sample(x, 0, a, np.zeros(3)), np.sqrt(a[0])*x)
        self.assertAlmostEqual(float(gaussian_kl(np.zeros(2), np.zeros(2))), 0.)

    def test_q_learning(self):
        q, _ = train_line_world(); np.testing.assert_array_equal(q[:-1].argmax(axis=1), [1,1,1,1])

    def test_efficiency(self):
        base = np.zeros((3, 4)); a = np.ones((3, 1)); b = np.ones((1, 4))
        np.testing.assert_array_equal(lora_weight(base, a, b, alpha=2), np.full((3,4), 2))
        x = np.array([-3., .1, 1., 3.]); q, s = symmetric_int8(x)
        self.assertLessEqual(np.max(np.abs(x - dequantize(q, s))), s / 2 + 1e-12)
        self.assertAlmostEqual(distillation_kl(x, x), 0.)


if __name__ == '__main__':
    unittest.main()
