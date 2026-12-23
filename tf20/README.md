# PLCIS | Standalone hardware benchmarking with TensorFlow 2.0

Run the hardware test on one device at a time. No RSU, cloud connection, simulator or training dataset is required for a forward-pass timing check. The scheduling example runs separately. Use the repository root (the directory containing `environment.py`) for all commands.

## Set up

The pinned Linux x86-64 CPU environment uses CPython 3.7.17 and TensorFlow 2.0.0. Keep this legacy environment isolated. Use locally trusted models and weights.

```bash
python3.7 -m venv .venv-tf20
source .venv-tf20/bin/activate
python -m pip install pip==23.3.2 setuptools==59.6.0 wheel==0.37.1
python -m pip install -r tf20/requirements.txt
python -m pip check
python -m unittest tf20.test_tf20 -v
```

The dependency file targets x86-64 CPU. ARM boards and GPU devices require a compatible TensorFlow build for their architecture and drivers. With a vendor installation, verify the actual TensorFlow version before comparing devices. The hardware-only path imports TensorFlow and NumPy. Use a separate environment for the other repository tools.

## Hardware workflow

Run each stage on the device that executes it. The examples use a single input per call. Keep the DNN, boundary, precision, power mode and batch size fixed when comparing devices.

| Stage | Device | Inputs |
| --- | --- | --- |
| Local DNN blocks | Raspberry Pi 3B+/4B or Jetson Nano/Orin Nano/Orin NX | Preprocessed image and prefix model |
| AN-CycleGAN forward pass | Same vehicle device | Prefix output, matching generator weights and selected noise level |
| Remaining DNN blocks | RSU or cloud host | Protected IR and matching suffix model |

### 1. Check the runtime

Run from the repository root after setup. Select `cpu` on Raspberry Pi. Use `gpu` for a Jetson or server with a compatible GPU runtime. The synthetic check exercises the runtime with random weights. Keep its output separate from measurements.

```bash
device=cpu
out=$(mktemp -d ./device-run-XXXXXX)
echo "$out"
python -m tf20.measure --device "$device" --shape 1 16 16 32 --warmup 5 --count 30 > "$out/check.json"
```

### 2. Prepare matching models and inputs

Export each DNN segment as a single-input, single-output Keras HDF5 model. Save its input as a finite float32 NHWC NumPy array. Use the same held-out example for all three stages. For each boundary, prepare `image.npy`, its prefix output `heldout.npy`, and the corresponding protected tensor `protected.npy` in advance. The benchmark writes metrics only. Transfer the protected tensor and suffix model to the execution host.

### 3. Measure the vehicle stages

Use the same shell as step 1. Replace 0.15 with the scheduled sigma for this boundary. The weights must match the generator built by `tf20.privacy.fit`.

```bash
python -m tf20.measure --device "$device" --ir image.npy --model prefix.h5 --warmup 5 --count 100 > "$out/prefix.json"
python -m tf20.measure --device "$device" --ir heldout.npy --weights generator.h5 --sigma 0.15 --warmup 5 --count 100 > "$out/generator.json"
```

For energy, repeat the generator run with a readable Linux sensor reporting **microwatts**. Set `RAIL` to the actual sensor path. Record the rail name and choose a run longer than several sensor refresh periods.

```bash
python -m tf20.measure --device "$device" --ir heldout.npy --weights generator.h5 --sigma 0.15 --rail "${RAIL:?Set RAIL to a microwatt sensor path}" --warmup 5 --count 100 > "$out/generator-energy.json"
```

### 4. Measure the RSU or cloud stage

Repeat step 1 on the execution host to initialize its own output directory and device selection. Run the suffix with the protected input from the same boundary.

```bash
python -m tf20.measure --device "$device" --ir protected.npy --model suffix.h5 --warmup 5 --count 100 > "$out/suffix.json"
```

### 5. Check and use the measurements

- Archive the JSON files with the board, power mode, DNN, split, weights, input ID and precision. Verify `device`, `tensorflow`, `input_shape`, `output_shape` and `model_source` before comparing runs.
- `mean_ms`, `median_ms` and `p95_ms` report milliseconds per call. Timing includes synchronization and output transfer to the host. Generator timing includes noise generation. Model loading and warmup are excluded.
- For batch size one, divide the prefix and generator means by 1,000 to obtain `local_s` and `generator_s`. Use the uploaded payload size in bytes times 8 divided by 1,000,000 for `mbit`. Profile suffix work in Gcycles separately for `remaining_gc`. Suffix time alone cannot determine cycles. Transport, queues and scheduling are separate from the model timings.
- `rail_mj_per_call` integrates sampled power over elapsed time and divides by the call count. It includes background consumption and sampling overhead. A missing sensor yields `null`. Keep measured rail energy separate from the simulator's power model.

## Train a split-specific generator

```python
import numpy as np
import tensorflow as tf
from tf20.privacy import fit

x = np.load("train_ir.npy", allow_pickle=False).astype("float32")
y = np.load("target_ir.npy", allow_pickle=False).astype("float32")
tail = tf.keras.models.load_model("suffix_logits.h5", compile=False)
import json
with open("profiles.json") as stream:
    levels = json.load(stream)[1]["noise_levels"]  # IRs and suffix for boundary 1
g = fit(x, lambda u: tail(u, training=False), epochs=20, target=y, noise_levels=levels)
g.save_weights("generator.h5")
```

The input and unpaired target are matching NHWC batches held in memory. The frozen suffix returns classification logits. Each epoch runs one discriminator and generator update on the supplied batch. Evaluation should use distinct held-out IRs. KL here is an output-distribution loss and does not determine reconstruction resistance.

## Simulate scheduling

```bash
python -m tf20.run --preset quick_test
python -m tf20.run --profiles profiles.json --save policy.h5 --decisions-out decisions.jsonl > metrics.json
python -m tf20.run --profiles profiles.json --episodes 0 --load policy.h5
```

Use `--profiles` for a boundary-profile JSON file and `--trace` for a NumPy position trace. Only the quick CLI preset allows synthetic profiles. Without a trace the simulator generates mobility. Supply at least max(training slots, evaluation slots) + 2 position frames in metres with shape (frames, EDs, 2). Each slot lasts one second. The checkpoint stores Q-network weights only. Keep the RSU count, boundary order and state encoding fixed when reloading.

One shared policy schedules each ED in turn and updates remaining RSU capacity before the next task. Each slot has one decision per ED. The state contains the active ED's two coordinates and velocity components, three vectors of length J (uplink rates, free capacities and availability times), cloud waiting time and normalized ED index. Masking restricts exploration and Double-DQN targets. The full output layer is still evaluated. The reported host action-selection time excludes environment and mask construction. Simulated inference delay is distinct from the device timing in `tf20.measure`.

This code provides new, repeatable runs. Original training logs, trained weights and raw device traces are not bundled.

## Profile and execution contract

The CLI reads [default](../configs/default.json) or [quick_test](../configs/quick_test.json). One training episode contains 200 slots by default, with one decision per ED per slot. Set `--eval-slots` independently. The Python helper `run()` keeps short smoke-test defaults. Use `--norm` for fixed feature scales. Raw state is the default.

Supply a JSON array ordered from fully remote to fully local. Include `local` and `remote` block lists, `local_s` and `generator_s` in seconds, `mbit` in Mbit, `remaining_gc` in Gcycles and five `pld` costs in [0, 1]. Each upload boundary needs five distinct nonnegative `noise_levels` in the same order as its costs. Timing is shared across noise levels within a boundary. Use profiles for the same model and device as the selected generators. The loader validates shape and range only.

A scheduler contact is required by default. Use `--allow-offline-local` to let a disconnected device run locally. Both modes check `--deadline-s` and `--energy-j`. A task with no feasible action is counted as dropped. Short tests may have no drops. The reported completion rate is conditional on the simulated workload.

The optional JSONL records use zero-based boundary and noise indices. To protect an uploaded IR on the vehicle, call `tf20.privacy.protect_selected(generators, ir, decision)` with the matching generator map and one record. The scheduler uses profiled costs and does not execute the vision model. Fully local decisions bypass protection. Synthetic runs without noise measurements cannot drive this helper for uploads.
