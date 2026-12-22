"""Standalone device benchmark for a forward generator or a Keras split model."""

import argparse
import json
import platform
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from .privacy import conv, protect


def watts(path):
    w = float(Path(path).read_text().strip()) / 1e6
    if not np.isfinite(w) or w < 0:
        raise ValueError("Expected a nonnegative microwatt reading")
    return w


def measure(op, count, warmup, rail=None):
    if count < 1 or warmup < 0:
        raise ValueError("Invalid repeat count")
    for _ in range(warmup):
        op().numpy()
    latency, power, stamps = [], [], []

    def sample():
        if rail:
            power.append(watts(rail))
            stamps.append(time.perf_counter())

    sample()
    for _ in range(count):
        start = time.perf_counter()
        output = op()
        y = output.numpy()  # synchronize device and include output transfer
        latency.append(1000 * (time.perf_counter() - start))
        sample()
    if not np.all(np.isfinite(y)):
        raise ValueError("Nonfinite model output")
    return dict(
        device=output.device,
        output_shape=list(y.shape),
        count=count,
        warmup=warmup,
        mean_ms=float(np.mean(latency)),
        median_ms=float(np.median(latency)),
        p95_ms=float(np.percentile(latency, 95)),
        rail=rail,
        rail_mj_per_call=(
            float(1000 * np.trapz(power, stamps) / count) if rail else None
        ),
    )


def benchmark(
    shape=(1, 16, 16, 32),
    ir=None,
    weights=None,
    model=None,
    sigma=0.15,
    count=30,
    warmup=5,
    rail=None,
    device="cpu",
    seed=7,
):
    if weights and model:
        raise ValueError("Choose weights or a complete model")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Invalid noise intensity")
    tf.random.set_seed(seed)
    if device not in ("cpu", "gpu"):
        raise ValueError("Unknown device")
    if device == "gpu" and not tf.config.experimental.list_physical_devices("GPU"):
        raise RuntimeError("No TensorFlow GPU device available")
    with tf.device("/" + device.upper() + ":0"):
        if ir:
            arr = np.load(ir, allow_pickle=False)
            if arr.ndim != 4 or min(arr.shape) < 1 or not np.all(np.isfinite(arr)):
                raise ValueError("Expected a finite NHWC batch")
            x = tf.convert_to_tensor(arr.astype("float32"))
        else:
            if len(shape) != 4 or min(shape) < 1:
                raise ValueError("Expected positive NHWC dimensions")
            x = tf.random.normal(shape)
        if model:
            net = tf.keras.models.load_model(model, compile=False)

            def forward():
                return net(x, training=False)

        else:
            net = conv(int(x.shape[-1]) + 1, int(x.shape[-1]))
            if weights:
                net.load_weights(weights)

            def forward():
                return protect(net, x, sigma)

        result = measure(forward, count, warmup, rail)
    if device == "gpu" and "GPU:" not in result["device"].upper():
        raise RuntimeError("Output placed on CPU, cannot report a GPU measurement")
    result.update(
        tensorflow=tf.__version__,
        machine=platform.machine(),
        system=platform.system(),
        input_shape=x.shape.as_list(),
        input_source=ir or "synthetic",
        model_source=model or weights or "random_weights",
        seed=seed,
        sigma=None if model else sigma,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--shape",
        type=int,
        nargs=4,
        default=(1, 16, 16, 32),
        metavar=("N", "H", "W", "C"),
    )
    p.add_argument("--ir", help="NHWC .npy tensor")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--weights", help="G_AB weights from tf20.privacy.fit (.h5)")
    group.add_argument(
        "--model", help="Complete single-input, single-output Keras .h5 model"
    )
    p.add_argument("--sigma", type=float, default=0.15)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--rail", help="Path to a Linux power sensor reporting microwatts")
    print(json.dumps(benchmark(**vars(p.parse_args())), indent=2))
