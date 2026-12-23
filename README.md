# PLCIS

PLCIS schedules collaborative inference across vehicles, roadside units and a cloud service. A single scheduler processes requests in order and reserves RSU capacity after each decision.

## Run the scheduler

Use an isolated Python 3.7 environment for the pinned TensorFlow 2.0 runtime. See the [installation and device guide](tf20/README.md) for platform requirements. The scheduler and hardware benchmark run independently.

```bash
python -m pip install pip==23.3.2 setuptools==59.6.0 wheel==0.37.1
python -m pip install -r tf20/requirements.txt
python -m unittest test_scheduling tf20.test_tf20 -v
python -m tf20.run --preset quick_test
```

The quick test uses a synthetic eight-block graph and simulated mobility. Its timings and completion rate describe the fixture only. For a profile-driven run, supply a [boundary profile](tf20/README.md#profile-and-execution-contract) and choose fresh output paths.

```bash
python -m tf20.run --profiles profiles.json --save policy.h5 --decisions-out actions.jsonl > metrics.json
python -m tf20.run --profiles profiles.json --episodes 0 --load policy.h5 --seed 11
```

| CLI preset | Episodes | Slots per episode | Evaluation slots | Batch | Input |
| --- | ---: | ---: | ---: | ---: | --- |
| [default](configs/default.json) | 1000 | 200 | 100 | 128 | External profiles |
| [quick_test](configs/quick_test.json) | 1 | 2 | 2 | 32 | Synthetic or external |

Each slot includes one decision per device. Use `--eds` and `--rsus` to vary the scenario. Supply `--trace` for external mobility. The JSON output includes training rewards, update counts, feasible action counts, dropped tasks and simulated inference delay. Action-selection timing excludes mask construction.

## Hardware workflow

1. Select the device runtime and run a synthetic check in a fresh output directory.
2. On the vehicle device, time the local DNN prefix and AN-CycleGAN generator separately using matching inputs and weights.
3. On the RSU or cloud host, time the DNN suffix with the corresponding protected IR.
4. Save latency statistics and optional power readings alongside the device settings. Convert the vehicle timings to seconds for the scheduler.

See the [hardware commands and metric definitions](tf20/README.md#hardware-workflow) or the [Chinese guide](START-HERE.md).

## Components

- [Partitioning](partition.py) groups layers and enumerates predecessor-closed cuts. The grouping limit controls granularity. Enumeration stops above the configured parallel-candidate cap.
- [Environment](environment.py) checks coverage, computing capacity, deadlines and energy budgets. Both scheduling CLIs require contact with a scheduler by default. Use `--allow-offline-local` only when local execution is allowed without coverage.
- [Policy](tf20/agents.py) samples feasible actions, masks next-state targets and trains a dueling network with prioritized replay.
- [IR protection](tf20/privacy.py) trains a generator per boundary. A recorded action identifies the generator and noise level. The simulator prices actions from input profiles.
- [Device benchmark](tf20/measure.py) times a generator or complete Keras model. Energy reporting requires a power sensor.

## Data and provenance

This repository provides a separate implementation for running new experiments. [Reference results](paper/) include digitized plots and tabulated values from the manuscript. They are kept separate from training inputs and run outputs. The original training logs, trained weights and raw device traces are not bundled. Preserve the profile source, model version, device, seed and runtime with each new run.

## Additional simulation and vision tools

The following root-level scripts use a separate Python 3.12 environment with PyTorch. For TensorFlow 2.0, use the commands above.

On Windows, double-click `Start-Windows.cmd`. For manual setup on Linux, the following example uses Python 3.12 and a CPU. The first run requires internet access to download dependencies and pretrained weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest tests -v
python run.py
python privacy.py
python pipeline.py
```

The default scheduling demo runs two episodes of ten slots each. `pipeline.py` uses pretrained MobileNetV3, sample images from scikit-image and CPU timings to generate `mobile_profiles.json` before running the scheduler. Timings vary by machine. If the unmodified model suffix yields a zero KL reference, the script issues a warning and leaves the value unchanged.

See [an example run](examples/pipeline.json) or reuse the [sample profiles](examples/mobile_profiles.json) with `python run.py --profiles examples/mobile_profiles.json`. After installing dependencies, you can run the unit tests, `run.py` and the untrained tiny model offline.

### Run comparison experiments

Run these commands from the repository root. The [experiment guide (Chinese)](START-HERE.md) gives additional details on input formats, device measurements and comparison protocols.

```bash
python -m unittest tests test_extensions -v
python study.py --study quick --out results/quick
python rq2.py --out results/privacy
python -m hardware.measure
```

Use `python study.py --study all` to run the full suite. Individual studies are `partitioning`, `sensitivity`, `optimality_gap`, `pareto`, `throughput`, `network_scale`, `privacy_load`, `bandwidth` and `ablation`. To compare a trained policy with an exact single-slot solution, use `python study.py --study optimality_gap`. The separate `experiments.py oracle` command evaluates a greedy policy.

### Profiling, mobility and scheduling

Install SUMO separately for mobility experiments and make sure `sumo` and `netgenerate` are on your PATH. The commands below write example outputs. Change the output paths to preserve previous runs.

```bash
python vision.py --model mobilenet_v3_large --weights > timing.json
python privacy.py --model mobilenet_v3_large --split 5 --lpips --epochs 3 > mobile.json
python -m pip install eclipse-sumo
python mobility.py
python run.py --trace trace.npy --eds 10 --slots 10
python run.py --kind saper --save policy.pt --norm
python experiments.py compare > examples/comparison.json
python experiments.py oracle > examples/oracle.json
python experiments.py phi > examples/phi.json
python plots.py
```

Available sweep parameters include `eds`, `rsus`, `bandwidth`, `batch`, `lr`, `alpha`, `norm` and `phi`. Comparisons use one seed by default. For independent runs, set `run.py --seed` separately and retain each output. Tasks within one run share a training history. Keep model download messages separate from JSON output.

The tests in `tests.py` compare partition enumeration on random directed acyclic graphs and capacity allocation on two-device instances against exhaustive search.

## Inputs and assumptions for the PyTorch tools

### Device profiles

The default eight-block graph uses synthetic values for `local_s`, `generator_s`, `mbit`, `remaining_gc` and `pld`. Supply a JSON array ordered by partition boundary, from fully remote to fully local. Use seconds for time, Mbit for data volume and Gcycles for remaining work. Each `pld` array contains five values.

If you have `dfc` and `kl_an`, run `python bridge.py input.json > profiles.json` and pass the result to `run.py --profiles profiles.json`. The demo estimates workload by multiplying CPU suffix time by an assumed 20 GHz clock rate. This estimate is a simulation input, not a measured instruction count.

### Scheduling

- The simulator holds channels and queues fixed within each slot. A single agent processes one task per device in sequence, deducting capacity after each decision. It updates and discounts once per device. The reward is the negative task cost, and reports aggregate costs by slot. This sequential approximation differs from selecting all vehicle actions simultaneously.
- The ten resource levels include zero, reserved for cloud or fully local execution. Offline local execution is optional. If no action is feasible, the simulator records a failure with unit cost, skips that training sample and disables bootstrapping into the empty action set. It omits attack success for tasks without uploads.
- Defaults include 5 W for the generator, 2 W for the device, 100 GHz for the cloud and random waiting times. The trace example assumes perfect one-step mobility prediction. Training and evaluation use separate seeds but share any supplied external trace.
- `--norm` scales features by predefined magnitudes. Throughput counts completions under the configured arrival rate. It does not estimate saturated service capacity.

### Images and evaluation

`--folder` expects an ImageFolder directory. The demo takes up to 128 sorted images, uses about 60% for training, one for validation and the rest for testing. The default examples use three images from scikit-image (`astronaut`, `coffee` and `rocket`) to check the pipeline.

For research evaluations, use authorized images, labels, bounding boxes and trained task models. Separate identities or cameras across splits as appropriate. The pretrained classification weights use ImageNet labels. These examples provide no formal privacy guarantee.

See [versions.txt](versions.txt) for the tested software environment. The original manuscript, private user information, third-party weights and restricted datasets are excluded.

## Data, software and references

- [VeRi](https://github.com/VehicleReId/VeRi) · [VeRi paper](https://doi.org/10.1109/ICME.2016.7553002)
- [torchvision](https://github.com/pytorch/vision) · [Darknet YOLOv2 configuration](https://github.com/pjreddie/darknet/blob/master/cfg/yolov2.cfg)
- [CycleGAN](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) · [SIMBA](https://github.com/aidecentralized/InferenceBenchmark) · [Collaborative inference inversion](https://github.com/zechenghe/Inverse_Collaborative_Inference)
- [Eclipse SUMO](https://github.com/eclipse-sumo/sumo) · [PER](https://arxiv.org/abs/1511.05952) · [Rainbow implementation](https://github.com/Kaixhin/Rainbow)

These links point to datasets, dependencies and methodological references. Each project retains its own licensing terms.
