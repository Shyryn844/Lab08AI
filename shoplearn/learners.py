"""Learning algorithms for the Lab 08 shop."""
import numpy as np

def bellman_backup(p_next, reward, mask, v, gamma):
    """Compute expected one-step return for every state/action pair."""
    q = reward + gamma * (p_next @ v).T
    return np.where(mask, q, -np.inf)

def epsilon_greedy(q, state, epsilon, mask, rng):
    """Choose a legal action using epsilon-greedy exploration."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])

def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Apply one in-place Q-learning update."""
    best_next = np.max(q[next_state, mask[next_state]])
    q[state, action] += alpha * (reward + gamma * best_next - q[state, action])
