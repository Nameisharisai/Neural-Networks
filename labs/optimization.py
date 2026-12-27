"""Layer normalization, inverted dropout, and Adam on a simple objective."""
import numpy as np


def layer_norm(x, eps=1e-5):
    x = np.asarray(x, dtype=float)
    return (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + eps)


def dropout(x, probability, rng, training=True):
    if not 0 <= probability < 1:
        raise ValueError('probability must be in [0, 1)')
    x = np.asarray(x, dtype=float)
    if not training or probability == 0:
        return x.copy()
    return x * (rng.random(x.shape) >= probability) / (1 - probability)


class Adam:
    def __init__(self, shape, learning_rate=0.05, beta1=0.9, beta2=0.999, eps=1e-8):
        self.m = np.zeros(shape); self.v = np.zeros(shape); self.t = 0
        self.lr, self.b1, self.b2, self.eps = learning_rate, beta1, beta2, eps

    def step(self, x, gradient):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * gradient
        self.v = self.b2 * self.v + (1 - self.b2) * gradient**2
        corrected_m = self.m / (1 - self.b1**self.t)
        corrected_v = self.v / (1 - self.b2**self.t)
        return x - self.lr * corrected_m / (np.sqrt(corrected_v) + self.eps)


def optimize_quadratic(steps=300):
    x = np.array([4., -3.]); optimum = np.array([1., 2.]); opt = Adam(x.shape)
    losses = []
    for _ in range(steps):
        g = x - optimum
        losses.append(float(np.dot(g, g) / 2))
        x = opt.step(x, g)
    return x, np.asarray(losses)


if __name__ == '__main__':
    x, loss = optimize_quadratic()
    print('Adam minimum:', x, 'loss:', loss[-1])
