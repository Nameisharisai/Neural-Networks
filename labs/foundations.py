"""Train a two-layer MLP on XOR using explicit NumPy backpropagation."""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def xor_data():
    return np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]), np.array([[0.], [1.], [1.], [0.]])


def train_xor(seed=7, steps=3000, lr=0.12):
    """Return training losses and predictions; no automatic differentiation."""
    x, y = xor_data()
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, 0.8, (2, 8)); b1 = np.zeros((1, 8))
    w2 = rng.normal(0, 0.8, (8, 1)); b2 = np.zeros((1, 1))
    losses = []
    for _ in range(steps):
        h = np.tanh(x @ w1 + b1)
        z = h @ w2 + b2
        p = sigmoid(z)
        # Stable binary cross entropy from logits.
        losses.append(float(np.mean(np.logaddexp(0, z) - y * z)))
        dz = (p - y) / len(x)
        dh = (dz @ w2.T) * (1 - h * h)
        w2 -= lr * (h.T @ dz); b2 -= lr * dz.sum(axis=0)
        w1 -= lr * (x.T @ dh); b1 -= lr * dh.sum(axis=0)
    return np.asarray(losses), sigmoid(np.tanh(x @ w1 + b1) @ w2 + b2)


if __name__ == '__main__':
    losses, predictions = train_xor()
    print(f'loss: {losses[0]:.4f} -> {losses[-1]:.4f}')
    print('XOR predictions:', np.round(predictions.ravel(), 4))
