"""Learn a policy in a tiny discrete line world using tabular Q-learning."""
import numpy as np


def train_line_world(length=5, episodes=250, seed=8, alpha=0.2, gamma=0.95, epsilon=0.2):
    if length < 2:
        raise ValueError('line must have at least two states')
    rng = np.random.default_rng(seed); q = np.zeros((length, 2))
    returns = []
    for _ in range(episodes):
        state = 0; total = 0.0
        for _ in range(length * 10):
            if rng.random() < epsilon:
                action = int(rng.integers(2))
            else:
                best = np.flatnonzero(q[state] == q[state].max()); action = int(rng.choice(best))
            nxt = min(length-1, max(0, state + (1 if action else -1)))
            done = nxt == length-1; reward = 1.0 if done else -0.02
            target = reward if done else reward + gamma * q[nxt].max()
            q[state, action] += alpha * (target - q[state, action])
            total += reward; state = nxt
            if done: break
        returns.append(total)
    return q, np.asarray(returns)


if __name__ == '__main__':
    q, returns = train_line_world()
    print('Q values:', np.round(q, 3))
    print('greedy actions (0 left, 1 right):', np.argmax(q[:-1], axis=1))
