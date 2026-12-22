"""Dueling Double DQN with feasible-action sampling and prioritized replay."""

from collections import deque
import numpy as np
import tensorflow as tf


def q_network(inputs, actions):
    state = tf.keras.Input(shape=(inputs,))
    dense = tf.keras.layers.Dense
    h = dense(64, activation="relu")(state)
    h = dense(64, activation="relu")(h)
    value = dense(1)(h)
    a = dense(actions)(h)
    centered = tf.keras.layers.Lambda(
        lambda x: x - tf.reduce_mean(x, axis=-1, keepdims=True)
    )(a)
    return tf.keras.Model(state, tf.keras.layers.Add()([value, centered]))


def targets(net, target, states, masks, rewards, done):
    # Online network selects; target network evaluates. Empty masks do not bootstrap.
    q = net(states)
    chosen = tf.argmax(
        tf.where(masks, q, tf.fill(tf.shape(q), -np.inf)), axis=1, output_type=tf.int32
    )
    pairs = tf.stack([tf.range(tf.shape(q)[0]), chosen], axis=1)
    bootstrap = tf.gather_nd(target(states), pairs)
    active = tf.logical_and(tf.reduce_any(masks, axis=1), tf.logical_not(done))
    return rewards + 0.9 * tf.where(active, bootstrap, tf.zeros_like(bootstrap))


class Agent:
    def __init__(self, d, a, kind="saper", batch=128, lr=0.001, alpha=0.6):
        if kind not in ("saper", "sa", "per", "d3qn") or not 1 <= batch <= 3000:
            raise ValueError("Invalid agent type or batch size")
        self.kind, self.batch = kind, batch
        self.net, self.target = q_network(d, a), q_network(d, a)
        self.target.set_weights(self.net.get_weights())
        self.opt = tf.keras.optimizers.Adam(learning_rate=lr)
        self.alpha = alpha if kind in ("saper", "per") else 0.0
        self.mem, self.pr = deque(maxlen=3000), deque(maxlen=3000)
        self.k = 0

    def act(self, s, m, temp):
        valid = np.flatnonzero(m)
        if not valid.size:
            return None
        q = self.net(tf.convert_to_tensor(s[None], tf.float32)).numpy()[0, valid]
        if temp > 0:
            if self.kind in ("saper", "sa"):
                p = np.exp((q.astype(np.float64) - q.max()) / temp)
                return int(np.random.choice(valid, p=p / p.sum()))
            if np.random.rand() < temp:
                return int(np.random.choice(valid))
        return int(valid[q.argmax()])

    def update(self, s, a, r, ns, nm, done):
        if a is None:
            return
        self.mem.append((s, a, r, ns, nm, done))
        self.pr.append(max(self.pr, default=1.0))
        if len(self.mem) < self.batch:
            return
        p = np.asarray(self.pr) ** self.alpha
        p /= p.sum()
        idx = np.random.choice(len(p), self.batch, p=p)
        s, a, r, ns, m, end = [
            tf.convert_to_tensor(np.asarray(col), dtype)
            for col, dtype in zip(
                zip(*(self.mem[i] for i in idx)),
                (tf.float32, tf.int32, tf.float32, tf.float32, tf.bool, tf.bool),
            )
        ]
        y = targets(self.net, self.target, ns, m, r, end)
        w = (len(p) * p[idx]) ** (-0.4)
        weights = tf.constant(w / w.max(), tf.float32)
        pairs = tf.stack([tf.range(self.batch), a], axis=1)
        with tf.GradientTape() as tape:
            delta = tf.gather_nd(self.net(s), pairs) - y
            loss = tf.reduce_mean(weights * tf.square(delta))
        variables = self.net.trainable_variables
        self.opt.apply_gradients(zip(tape.gradient(loss, variables), variables))
        errors = tf.abs(tf.gather_nd(self.net(s), pairs) - y).numpy()
        for i, e in zip(idx, errors):
            self.pr[int(i)] = float(e) + 1e-6
        self.k += 1
        if self.k % 10 == 0:
            self.target.set_weights(self.net.get_weights())
