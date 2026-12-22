# PLCIS | Standalone hardware benchmarking with TensorFlow 2.0

Run the hardware test on one device at a time. No RSU, cloud connection, simulator or training dataset is required for a forward-pass timing check. The scheduling example runs separately. Use the repository root (the directory containing `environment.py`) for all commands.

## Set up

Tested on Linux x86-64 CPU with CPython 3.7.17 and TensorFlow 2.0.0. Keep this legacy environment isolated. Use locally trusted models and weights.

```bash
python3.7 -m venv .venv-tf20
source .venv-tf20/bin/activate
python -m pip install pip==23.3.2 setuptools==59.6.0 wheel==0.37.1
python -m pip install -r tf20/requirements.txt
python -m pip check
python -m unittest tf20.test_tf20 -v
```

The dependency file targets x86-64 CPU. ARM boards and GPU devices require a compatible TensorFlow build for their architecture and drivers. With a vendor installation, verify the actual TensorFlow version before comparing devices. The hardware-only path imports TensorFlow and NumPy. Use a separate environment for the other repository tools.

## Measure a single device

```bash
python -m tf20.measure --shape 1 16 16 32 --warmup 5 --count 30
python -m tf20.measure --ir heldout.npy --weights generator.h5 --sigma 0.15 --count 100
python -m tf20.measure --ir heldout.npy --model split_model.h5 --count 100
```

- The first command uses a synthetic NHWC tensor and random weights to check the device. Use an actual IR batch and weights for experiments.
- The second command loads weights from `tf20.privacy.fit`. It measures a residual generator with a Gaussian noise channel, including noise generation and output transfer to the host.
- The third accepts a complete single-input, single-output Keras HDF5 model. Include any required noise and preprocessing in the model or input. Use a batch of one to measure per-task latency.
- Set `--device gpu` only with a GPU-enabled runtime. Record the board, power mode, DNN, split, precision, batch and weights with the JSON output. Mean, median and p95 are milliseconds per call. Model loading and warmup are excluded.
- Optional `--rail /path/to/power1_input` reads a Linux sensor in microwatts. The trapezoidal integral divided by the call count is gross rail energy (mJ/call), including background load and sampling overhead. A sensor with a slow refresh rate needs a sufficiently long measurement window. Without a sensor this field is null.

## Train a split-specific generator

```python
import numpy as np
import tensorflow as tf
from tf20.privacy import fit

x = np.load("train_ir.npy", allow_pickle=False).astype("float32")
y = np.load("target_ir.npy", allow_pickle=False).astype("float32")
tail = tf.keras.models.load_model("suffix_logits.h5", compile=False)
g = fit(x, lambda u: tail(u, training=False), epochs=20, target=y)
g.save_weights("generator.h5")
```

The input and unpaired target are matching NHWC batches held in memory. The frozen suffix returns classification logits. Each epoch runs one discriminator and generator update on the supplied batch. Evaluation should use distinct held-out IRs. KL here is an output-distribution loss and does not determine reconstruction resistance.

## Simulate scheduling

```bash
python -m tf20.run --eds 30 --rsus 5 --slots 2 --episodes 1 --batch 32 --save policy.h5
python -m tf20.run --eds 30 --rsus 5 --episodes 0 --load policy.h5
```

Use `--profiles` for a boundary-profile JSON file and `--trace` for a NumPy position trace. Without these files the simulation uses the synthetic DABP demo graph and simulated mobility. The checkpoint stores Q-network weights only. Keep the RSU count, boundary order and state encoding fixed when reloading.

One shared policy schedules each ED in turn and updates remaining RSU capacity before the next task. Each slot has one decision per ED. The state contains the active ED's two coordinates and velocity components, three vectors of length J (uplink rates, free capacities and availability times), cloud waiting time and normalized ED index. Masking restricts exploration and Double-DQN targets. The full output layer is still evaluated. The reported host action-selection time excludes environment and mask construction. Simulated inference delay is distinct from the device timing in `tf20.measure`.

This code provides new, repeatable runs. Original training logs, trained weights and raw device traces are not bundled.
