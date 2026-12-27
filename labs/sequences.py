"""Explicit RNN and LSTM forward computation on short synthetic sequences."""
import numpy as np


def rnn_forward(sequence, w_input, w_hidden, bias, initial=None):
    """sequence: (time, input), return all hidden states (time, hidden)."""
    h = np.zeros(w_hidden.shape[0]) if initial is None else np.asarray(initial).copy()
    states = []
    for token in sequence:
        h = np.tanh(token @ w_input + h @ w_hidden + bias)
        states.append(h.copy())
    return np.stack(states) if states else np.empty((0, h.size))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def lstm_forward(sequence, weight, bias, hidden_size):
    """Concatenate input/previous hidden state and compute four LSTM gates."""
    h = np.zeros(hidden_size); c = np.zeros(hidden_size)
    hidden_states, cell_states = [], []
    for token in sequence:
        gates = np.concatenate([token, h]) @ weight + bias
        i, f, candidate, o = np.split(gates, 4)
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(candidate)
        h = sigmoid(o) * np.tanh(c)
        hidden_states.append(h.copy()); cell_states.append(c.copy())
    if not hidden_states:
        empty = np.empty((0, hidden_size)); return empty, empty.copy()
    return np.stack(hidden_states), np.stack(cell_states)


if __name__ == '__main__':
    rng = np.random.default_rng(4)
    tokens = rng.normal(size=(5, 3)); weights = rng.normal(scale=0.2, size=(7, 16))
    hidden, cells = lstm_forward(tokens, weights, np.zeros(16), 4)
    print('LSTM hidden shape:', hidden.shape, 'cell shape:', cells.shape)
