# PLCIS: Privacy-Aware and Low-Latency Collaborative Inference Services in Vehicular Edge Computing

[Paper results](paper/) · [Figures 8–19](paper/PLCIS.pdf) · [Experimental settings](paper/settings.json) · [Table IV](paper/table04.csv) · [Table V](paper/table05.csv)

PLCIS coordinates inference across vehicles, roadside units (RSUs) and the cloud. It balances inference latency and privacy by deciding where to split a model, how to protect intermediate representations (IRs) and where to run the remaining computation.

- **DABP** identifies partition boundaries that respect dependencies between model blocks.
- **AN-CycleGAN** protects IRs on the vehicle before transmission using adaptive noise.
- **SAPER-D3QN** selects a feasible combination of RSU, partition boundary, noise level, execution site and computing resources.

## Explore the paper results

The [results directory](paper/) contains tables transcribed from the manuscript, data digitized from its figures and scripts for checking and redrawing the results. Run `python paper/check.py` from the repository root to verify the reference files.

## Standalone hardware code · TensorFlow 2.0

The [device benchmark](tf20/README.md) measures forward-pass latency on a single device and reports energy when a power sensor is available. Use a trained AN-CycleGAN generator or a complete Keras model. The [SAPER-D3QN scheduler](tf20/run.py) runs a separate simulation using one shared policy across EDs.

From the repository root, in a dedicated Python 3.7 environment on Linux x86-64:

```bash
python -m pip install pip==23.3.2 setuptools==59.6.0 wheel==0.37.1
python -m pip install -r tf20/requirements.txt
python -m tf20.measure --count 30
python -m tf20.run --eds 30 --rsus 5
python -m unittest tf20.test_tf20 -v
```

The first measurement uses synthetic inputs and random weights. See the [hardware guide](tf20/README.md) for device prerequisites, trained weights and power readings. Record new runs separately from the paper results. The original training logs and raw device measurements are unavailable here.

## Experimental setup

The testbed combines hardware inference on embedded devices, RSU laptops and a cloud cluster with vehicle mobility simulated in SUMO. The five embedded platforms represent device types. The number of simulated vehicles varies by experiment.

[![Fig. 7. Cloud, RSU and vehicle hardware with SUMO mobility simulation](paper/setup/fig07-testbed.jpg)](paper/setup/fig07-testbed.jpg)

**Fig. 7. Cloud–edge–vehicle inference testbed.** The cloud cluster uses NVIDIA A100 GPUs. Laptops with GeForce RTX 5060 and RTX 5070 Ti Laptop GPUs emulate roadside units (RSUs). The vehicle layer includes two Raspberry Pi models and three NVIDIA Jetson platforms. SUMO simulates traffic on road networks derived from OpenStreetMap.

| Table II · Experimental parameters | Table III · Hyperparameters |
|:---:|:---:|
| [![Network, device, delay and energy settings](paper/setup/table02-settings.png)](paper/setup/table02-settings.png) | [![Training, replay, annealing and generator settings](paper/setup/table03-hyperparameters.png)](paper/setup/table03-hyperparameters.png) |

Click any image for full resolution. [Machine-readable settings](paper/settings.json). Table II specifies 100 evaluation slots. Table III specifies 1,000 training episodes with 200 steps per episode.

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

Use `python study.py --study all` for the studies corresponding to Table IV and Figs. 12–19. To compare a trained policy with an exact single-slot solution, use `python study.py --study fig13`. The separate `experiments.py oracle` command evaluates a greedy policy.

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

## Additional tools by paper section

| Paper section | Implementation and scope |
|---|---|
| Figs. 1–3, Algorithm 1 | `partition.py` accepts a single-output layer graph. The reconstructed grouping rule selects the first complete merge in topological order and limits chains and blocks to six layers by default. DABP enumerates predecessor-closed sets, removes duplicates and retains both endpoints. It raises an error above 18 parallel candidates. The six vision models use manually defined stages. |
| Figs. 4–5, Algorithm 2 | `privacy.py` uses two generators and two discriminators with least-squares adversarial loss, bidirectional L1 cycle loss and downstream KL loss. The latter two weights are 10 and 1. The reconstruction uses shuffled, perturbed features as the target domain and noise standard deviations from 0.05 to 0.25. The forward generator uses conditional residual convolutions. `bridge.py` computes the scheduling cost in Eq. (18). KL divergence does not measure attack success. |
| Fig. 6, Algorithm 3 | `agents.py` implements dueling Double DQN, current- and next-state action masks, Boltzmann annealing, prioritized replay and Adam. The target network synchronizes every 10 updates. Replay capacity is 3,000, batch size is 128, α = 0.6, β = 0.4, γ = 0.9 and deployment temperature is 0.01. |
| Fig. 7, Tables II–III | `environment.py` and `mobility.py` support synthetic traces and SUMO floating-car data. The example uses a grid road network. The original OpenStreetMap routes and container cluster are outside the simulation. |
| Figs. 8–10, Table V | `privacy.py` trains deconvolutional and encoder–decoder attacks separately for each protection method and reports PSNR, SSIM and optional LPIPS. `metrics.py` computes label attack success, classification accuracy and all-point interpolated mAP at one IoU threshold from supplied labels and predictions. The clipped-noise baseline has no calibrated differential privacy budget. |
| Figs. 11 and 15 | `vision.py` checks split consistency and measures latency for `alexnet`, `vgg16`, `inception_v3`, `vit_l_16`, `mobilenet_v3_large` and `yolov2`. The first five use torchvision. YOLOv2 requires a compatible `state_dict` and returns raw head outputs without box decoding or non-maximum suppression. ViT tokens require an IR adapter. Power, download latency and concurrent throughput require separate device measurements. |
| Figs. 12–14 | `experiments.py` supports hyperparameter sweeps, normalization, Pareto analysis and exact single-slot capacity optimization by dynamic programming for 2–5 devices with 15 seeds per size. Its oracle comparison uses sequential greedy decisions. |
| Figs. 16–19, Table IV | The simulator supports device, RSU and bandwidth sweeps and scheduler ablations. ALI, AEI, minimum-delay, virtual-queue, PPO and discrete SAC controls simplify the published protocols for compression, cold starts and queuing. The topological-prefix control is distinct from DALP and AMSAC. The simulations do not reproduce every original comparison. |

## Inputs and simulation assumptions

### Device profiles

The default eight-block graph uses synthetic values for `local_s`, `generator_s`, `mbit`, `remaining_gc` and `pld`. Supply a JSON array ordered by partition boundary, from fully remote to fully local. Use seconds for time, Mbit for data volume and Gcycles for remaining work. Each `pld` array contains five values.

If you have `dfc` and `kl_an`, run `python bridge.py input.json > profiles.json` and pass the result to `run.py --profiles profiles.json`. The demo estimates workload by multiplying CPU suffix time by an assumed 20 GHz clock rate. This estimate is a simulation input, not a measured instruction count.

### Scheduling

- The simulator holds channels and queues fixed within each slot. A single agent processes one task per device in sequence, deducting capacity after each decision. It updates and discounts once per device. The reward is the negative task cost, and reports aggregate costs by slot. This sequential approximation differs from selecting all vehicle actions simultaneously.
- The ten resource levels include zero, reserved for cloud or fully local execution. Local execution remains available outside RSU coverage. If no action is feasible, the simulator records a failure with unit cost, skips that training sample and disables bootstrapping into the empty action set. It omits attack success for tasks without uploads.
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
