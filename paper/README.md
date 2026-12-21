# PLCIS experimental results

**PLCIS: Privacy-Aware and Low-Latency Collaborative Inference Services in Vehicular Edge Computing**

[Redrawn figures 8–19](PLCIS.pdf) · [Hardware and parameters](settings.json) · [Verify](check.py) · [Plot](plot.py) · [Experiment guide (Chinese)](../START-HERE.md)

These files document the manuscript's reported results. Tables were transcribed from the paper. Figure values were recovered from PDF vectors or annotations. The PyTorch experiments elsewhere in the repository run independently. The CSV files contain no per-run logs and should never be used as training targets or passed off as fresh measurements.

The paper reports experiments using TensorFlow 2.0. The independent PyTorch implementation uses different inputs and experimental protocols. The original training logs, device measurements, model weights and restricted images are not included.

## Experimental setup

The testbed combines hardware inference on embedded devices, RSU laptops and a cloud cluster with vehicle mobility simulated in SUMO. The five embedded platforms represent device types. The number of simulated vehicles varies by experiment.

[![Fig. 7. Cloud, RSU and vehicle hardware with SUMO mobility simulation](setup/fig07-testbed.jpg)](setup/fig07-testbed.jpg)

**Fig. 7. Cloud–edge–vehicle inference testbed.** The cloud cluster uses NVIDIA A100 GPUs. Laptops with GeForce RTX 5060 and RTX 5070 Ti Laptop GPUs emulate roadside units (RSUs). The vehicle layer includes two Raspberry Pi models and three NVIDIA Jetson platforms. SUMO simulates traffic on road networks derived from OpenStreetMap.

| Table II · Experimental parameters | Table III · Hyperparameters |
|:---:|:---:|
| [![Network, device, delay and energy settings](setup/table02-settings.png)](setup/table02-settings.png) | [![Training, replay, annealing and generator settings](setup/table03-hyperparameters.png)](setup/table03-hyperparameters.png) |

Click any image for full resolution. [Machine-readable settings](settings.json). Table II specifies 100 evaluation slots. Table III specifies 1,000 training episodes with 200 steps per episode.

## Read the results

| Study | Data | What to compare |
|---|---|---|
| Setup · Fig. 7, Tables II–III | [settings.json](settings.json) | Hardware, mobility, radio, compute, budgets and training settings |
| RQ1 · Table IV | [Partitioning](table04.csv) | DABP, DALP and AMSAC across four models at 10, 20 and 30 EDs |
| RQ2 · Fig. 8 | [Deconvolutional attack](fig08.csv) | VGG16 and YOLOv2 reconstruction SSIM, LPIPS and PSNR |
| Fig. 9 | [Encoder–decoder attack](fig09.csv) | Reconstruction SSIM on VGG16, YOLOv2 and AlexNet |
| Fig. 10 | [Leakage and noise](fig10.csv) | PL by boundary and AlexNet SSIM by noise level |
| Fig. 11 | [Device overhead](fig11.csv) | One-time download time and energy, per-task generator latency and energy |
| Table V | [Task utility](table05.csv) | VGG16 classification accuracy and YOLOv2 detection mAP, both in percent |
| RQ3 · Fig. 12 | [Batch](fig12a.csv) · [PER](fig12b.csv) · [Learning rate](fig12c.csv) · [Variants](fig12d.csv) | Displayed reward trends, 1,000 iterations per curve |
| Fig. 13 | [Small instances](fig13.csv) | Per-slot cost ratios for 2–5 EDs, 15 instances per size |
| Fig. 14 | [Empirical trade-offs](fig14.csv) | Delay vs. scheduling privacy cost for six methods |
| Fig. 15 | [Hardware comparison](fig15.csv) | Speedup and throughput across six DNNs and three Jetson platforms |
| Fig. 16 | [Scalability](fig16.csv) | AID vs. RSUs, density, SNR and DNN model |
| Fig. 17 | [PL by ED count](fig17.csv) | YOLOv2 and AlexNet, 10–30 EDs |
| Fig. 18 | [Bandwidth](fig18.csv) | Delay, completion rate, cost and speedup at 20–40 MHz |
| Fig. 19 | [Ablation](fig19.csv) | Full PLCIS and four substitutions, 10–30 EDs |

## Check and redraw

Run at the repository root with Python 3.10 or newer. Checking requires only the standard library. Plotting requires Matplotlib. The scripts do not train a model, access the network or import the simulator.

```bash
python paper/check.py
python -m pip install matplotlib
python paper/plot.py --out results/paper-redraw
```

The second script writes a 12-page PDF and 12 PNGs. Choose a new output directory to retain previous plots. The checks validate [file hashes](SHA256SUMS), table comparisons, curve lengths and selected numerical claims. They do not establish statistical significance or replicate training.

### RQ1 · Dependency-aware partitioning

DABP builds candidate splits offline. Every local block must have all its predecessors on the device. For a branched graph, the boundary index need not equal the number of local blocks. Table IV compares both delay and deadline completion. DABP leads on both metrics in 10 of 12 settings. AMSAC leads on VGG16 and AlexNet at 10 EDs. At 30 EDs, YOLOv2 delay falls from 0.215 s with DALP to 0.201 s with DABP, while TCR rises from 85.3% to 88.9%. **AMSAC** is the confirmed third method in Table IV. Neur appears separately in the scheduling experiments.

### RQ2 · Protection, utility and device overhead

The evaluation trains separate inversion models per boundary and protection method on auxiliary IR–image pairs, then evaluates held-out images. Lower reconstruction SSIM and PSNR and higher LPIPS indicate less faithful reconstructions under the tested attacks. For VGG16 at Block 1, SSIM changes from 0.982 to 0.768 in Fig. 8 and from 0.986 to 0.772 in Fig. 9 when switching from Raw IR to AN-CycleGAN. Table V gives the utility cost. At that split, accuracy falls from 80.0% to 75.7%. AN-CycleGAN leads the four protection methods in 11 of 12 rows. DP-IR leads at VGG16 Block 4.

On Raspberry Pi 4B, AlexNet generator inference takes 98.5 ms at Block 1 and 18.6 ms at Block 5. The estimated Block 1 energy is 492.5 mJ. Account for the initial generator download separately from each request.

### RQ3 · Scheduling

The scheduler selects RSU, partition boundary, noise level, execution site and computing resources. Feasibility screening applies to action selection and next-state targets. The nominal grid includes zero and nine positive resource levels. The paper uses a batch of 128, PER exponent 0.6 and Adam learning rate 0.001. Fig. 12 uses the plotted iteration index. Table III reports 1,000 episodes and H = 200, while Table II specifies 100 evaluation slots. These are distinct settings.

- **Fig. 13** uses the optimal discrete per-slot cost divided by the scheduler cost, including generator inference. For ratio r the relative gap in percent is 100 × (1/r − 1). This calculation uses the displayed ratios. It cannot recover the distribution of individual gaps.
- **Fig. 14** reports an empirical trade-off. The manuscript selects φ = 0.5 by the minimum distance to the ideal point after min–max scaling nondominated configurations. Individual φ labels cannot be inferred for every point.
- **Fig. 15** shows AlexNet at 1.30× local speed and 5.45 tasks/s on Orin NX 16 GB. Speedup is relative to local inference on the same platform.
- **Fig. 16** shows SAPER-D3QN delay declining from 0.245 to 0.122 s as RSUs increase from 2 to 10, a 50.2% reduction.
- **Fig. 17** gives PL of 0.059 for YOLOv2 and 0.050 for AlexNet at 30 EDs. Relative reductions against D3QN are 27.16% and 33.33%.
- **Fig. 18** reports 0.165 and 0.171 s delay and 96.3% and 97.2% completion for YOLOv2 and AlexNet at 40 MHz. AlexNet cost and speedup are 0.111 and 1.43×.

### Fig. 19 · Ablation at 30 EDs

| Variant | Replacement | AID (s) | PL | SSIM |
|---|---|---:|---:|---:|
| PLCIS | Full framework | 0.202 | 0.067 | 0.189 |
| w/o DABP | DALP | 0.228 | 0.082 | 0.311 |
| w/o AN | Standard CycleGAN | 0.194 | 0.114 | 0.637 |
| D3QN-based | Conventional D3QN | 0.218 | 0.074 | 0.256 |
| w/o DABP+AN | DALP and standard CycleGAN | 0.242 | 0.136 | 0.767 |

Relative to standard CycleGAN, the full framework adds 8 ms and reduces PL by 41.2% and reconstruction SSIM by 70.3%. The comparison changes the protection method, so 8 ms is the difference in end-to-end delay between variants.

![Redrawn ablation curves](fig19.png)

## Interpretation and provenance

- Most CSVs use one row per panel, metric, context, horizontal-axis value and series. Seconds, milliseconds, joules, millijoules, dB and tasks/s appear in metric names. AP means acceleration relative to local inference. TCR is a percentage. Table V loss is a percentage-point difference from Raw IR. Relative reductions use (baseline − method) / baseline.
- PL is an attack success fraction. Reconstruction SSIM compares images. The scheduler uses a KL-based heuristic cost, with delay and privacy reference scales 2 s and 1. These measures are distinct. No differential privacy guarantee follows from the reconstruction results.
- Fig. 17 preserves the plotted ALI series. Fully local inference transmits no IR. The attacker observation for this series needs clarification before treating it as a comparable transmission attack. Fig. 16(b) includes a 0.2 ED/km² point outside the nominal 10–30 ED range on 25 km². The figure axis is preserved.
- Coordinates were mapped linearly from PDF tick marks using bar tops and curve vertices. The two vertical ranges in Fig. 17 were calibrated separately. Constant lines use their displayed level at each tick. Fig. 8(b) Raw IR at Block 1 sits on the baseline and is recorded as a graphical zero. Fig. 10(c) endpoints 0.465 and 0.245 correspond to the rounded text values 0.47 and 0.25.
- Fig. 12 contains the visible trend lines only. Fig. 13 retains annotated ratios and reported gaps only. Plots omit error bars, background traces and box distributions. Digitized decimals reflect the drawing precision. No confidence intervals or per-seed observations were inferred.
- The source PDF has SHA-256 `567e08b5b23935bf8564665f31b303d166a362e172437355f6148ec33f709cd5`. [Extraction notes and script](extract.py) apply to this version only. The manuscript, VeRi images and device records are excluded.

## Running independent experiments

See [the experiment guide](../START-HERE.md) for inputs. Use [partition.py](../partition.py) for graph candidates, [rq2.py](../rq2.py) for inversion runs, [hardware](../hardware) for local profiling and [study.py](../study.py) for scheduling. Store new outputs separately. The prefix control does not implement DALP or AMSAC. The reconstruction's sweep grids, attacks and data splits differ from the paper. Matching the original trials would require the original model checkpoints, splits, device profiles, full traces and seeds. The reference files are never loaded by the scheduler.
