"""TensorFlow 2.0 AN-CycleGAN for one spatial split. Tensors use NHWC."""

import math
import tensorflow as tf


def conv(inputs, outputs):
    return tf.keras.Sequential(
        [
            tf.keras.layers.Conv2D(
                16, 3, padding="same", input_shape=(None, None, inputs)
            ),
            tf.keras.layers.LeakyReLU(alpha=0.2),
            tf.keras.layers.Conv2D(outputs, 3, padding="same"),
        ]
    )


def protect(generator, x, sigma):
    z = tf.random.normal(tf.shape(x[..., :1]), dtype=x.dtype) * sigma
    return x + generator(tf.concat([x, z], axis=-1))


def protect_selected(generators, x, decision):
    """Apply the generator for the scheduled boundary to a matching IR batch."""
    if not decision["completed"]:
        raise ValueError("A dropped task has no IR to protect")
    if decision["noise_index"] is None:
        return x
    sigma = decision["sigma"]
    if sigma is None or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Missing or invalid noise level for this boundary")
    return protect(generators[decision["boundary"]], x, sigma)


def kl(original, transformed):
    p = tf.nn.log_softmax(original, axis=-1)
    q = tf.nn.log_softmax(transformed, axis=-1)
    return tf.maximum(0.0, tf.reduce_mean(tf.reduce_sum(tf.exp(p) * (p - q), axis=-1)))


def fit(x, tail, epochs=3, adaptive=True, target=None, noise_levels=None):
    """Train on spatial IRs. tail returns logits with training disabled.
    Provide an unpaired target batch of matching shape for a device experiment.
    The fallback shuffled/noisy domain is for smoke tests.
    """
    if noise_levels is None:
        if adaptive and target is not None:
            raise ValueError("Provide noise_levels for the selected boundary")
        noise_levels = (0.05, 0.10, 0.15, 0.20, 0.25)
    levels = tuple(float(v) for v in noise_levels)
    if not levels or any(not math.isfinite(v) or v < 0 for v in levels):
        raise ValueError("Invalid noise levels")
    x = tf.convert_to_tensor(x, tf.float32)
    c = int(x.shape[-1])
    g, h = conv(c + 1, c), conv(c, c)
    da, db = conv(c, 1), conv(c, 1)
    go = tf.keras.optimizers.Adam(learning_rate=0.0002)
    do = tf.keras.optimizers.Adam(learning_rate=0.0002)
    if target is not None:
        target = tf.convert_to_tensor(target, tf.float32)
        if target.shape != x.shape:
            raise ValueError("Target batch must match IR shape")
    mse = lambda logits, label: tf.reduce_mean(tf.square(logits - label))
    for k in range(epochs):
        # Train across the boundary's supported levels. The policy chooses at inference.
        sigma = (
            tf.gather(
                tf.constant(levels, tf.float32),
                tf.random.uniform([], maxval=len(levels), dtype=tf.int32),
            )
            if adaptive
            else 0.0
        )
        y = tf.random.shuffle(target if target is not None else x)
        if target is None:
            y = y + 0.2 * tf.random.normal(tf.shape(x))
        b, a = protect(g, x, sigma), h(y)
        with tf.GradientTape() as tape:
            dloss = (
                mse(da(x), 1.0) + mse(da(a), 0.0) + mse(db(y), 1.0) + mse(db(b), 0.0)
            )
        dv = da.trainable_variables + db.trainable_variables
        do.apply_gradients(zip(tape.gradient(dloss, dv), dv))
        with tf.GradientTape() as tape:
            b, a = protect(g, x, sigma), h(y)
            adv = mse(da(a), 1.0) + mse(db(b), 1.0)
            cycle = tf.reduce_mean(tf.abs(h(b) - x)) + tf.reduce_mean(
                tf.abs(protect(g, a, sigma) - y)
            )
            sem = kl(tail(x), tail(b)) if adaptive else 0.0
            loss = adv + 10.0 * cycle + sem
        gv = g.trainable_variables + h.trainable_variables
        go.apply_gradients(zip(tape.gradient(loss, gv), gv))
    return g
