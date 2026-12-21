# PLCIS: Privacy-Aware and Low-Latency Collaborative Inference Services in Vehicular Edge Computing

[**Paper results · 论文实验数据**](paper/) · [Figures 8–19 · 重绘图集](paper/PLCIS.pdf) · [Tables II–III · 参数](paper/settings.json) · [Table IV](paper/table04.csv) · [Table V](paper/table05.csv)

The [paper directory](paper/) contains transcribed tables, digitized figure data and scripts to check and redraw the reported results. Run `python paper/check.py` from the repository root. These reference values are separate from the outputs of the independent PyTorch implementation.

论文结果与独立运行结果分开存放。请在 [paper](paper/) 中按图表编号查询数据、来源和复算方法。原始训练日志及设备采样记录未公开。

## Overview

This repository provides a PyTorch implementation of PLCIS, a framework for privacy-aware and low-latency collaborative inference services in vehicular edge computing (VEC). It integrates dependency-aware block partitioning (DABP), adaptive-noise CycleGAN (AN-CycleGAN), and SAPER-D3QN for joint inference scheduling and resource allocation.

本仓库提供了 PLCIS 的 PyTorch 实现。PLCIS 是一种面向车联网边缘计算环境的隐私感知低时延协同推理服务框架，集成了依赖感知块划分算法 DABP、自适应噪声生成对抗网络 AN-CycleGAN 和 SAPER-D3QN 算法，实现推理调度与资源分配的联合优化。

The repository includes algorithm implementations, simulation environments, experimental configurations, and evaluation scripts to facilitate reproducibility and further research. The provided examples demonstrate the execution of the proposed framework using public data and configurable simulation scenarios.

本仓库包含算法实现、仿真环境、实验参数配置及评估脚本，以支持实验复现和进一步研究。所提供的示例基于公开数据和可配置的仿真场景展示了所提出框架的运行过程。

## Experimental setup · 实验环境与参数

The testbed combines hardware inference on embedded devices, RSU laptops and a cloud cluster with vehicle mobility simulated in SUMO. The five embedded platforms represent device types. The number of simulated vehicles varies by experiment.

[![Fig. 7. Cloud, RSU and vehicle hardware with SUMO mobility simulation](paper/setup/fig07-testbed.jpg)](paper/setup/fig07-testbed.jpg)

**Fig. 7 · 云边车协同推理实验平台**  
云端采用 NVIDIA A100，路侧使用搭载 RTX 5060 和 RTX 5070 Ti 的笔记本模拟 RSU。车端包括两种 Raspberry Pi 和三种 Jetson 平台。SUMO 根据 OpenStreetMap 路网模拟车辆移动。

| Table II · Experimental parameters 实验参数 | Table III · Hyperparameters 算法超参数 |
|:---:|:---:|
| [![Network, device, delay and energy settings](paper/setup/table02-settings.png)](paper/setup/table02-settings.png) | [![Training, replay, annealing and generator settings](paper/setup/table03-hyperparameters.png)](paper/setup/table03-hyperparameters.png) |

Click any image for full resolution. [Machine-readable settings](paper/settings.json) · 点击图片查看原图。表 II 的 100 个评估时隙与表 III 的 1,000 个训练回合和每回合 200 步分别列示。

## Running the experiments · 实验入口

See [the experiment guide](START-HERE.md) for input formats, hardware measurements and the scope of each comparison. The default experiments use synthetic profiles or public samples. Their outputs validate the implementation and do not establish the numerical results reported in the manuscript.

Windows 用户可双击 `Start-Windows.cmd`。其他平台安装依赖后，在项目根目录运行以下命令。详见[实验指南](START-HERE.md)。

```bash
python -m unittest tests test_extensions -v
python study.py --study quick --out results/quick
python rq2.py --out results/privacy
python -m hardware.measure
```

表 IV 与图 12–19 的批量入口为 `study.py --study all`。下文的 `experiments.py oracle` 保留贪心对照。要比较训练后的 SAPER-D3QN 与单时隙精确解，请运行 `python study.py --study fig13`。

## 快速开始

Python 3.12，Linux CPU。完整运行需联网获取公开权重。SUMO 依赖另装，确保 sumo 和 netgenerate 在 PATH 中。
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest tests -v
python run.py
python privacy.py
python pipeline.py
```
默认 2 轮各 10 个时隙用于流程验证。pipeline.py 用预训练 MobileNetV3、scikit-image 示例图像和 CPU 计时，生成 mobile_profiles.json，然后执行调度。直接续算的 KL 参考可能为零，此时会报警，绝不添加虚构隐私收益。examples/pipeline.json 保存了一次实际运行。每次 CPU 计时不同。examples/mobile_profiles.json 可直接作为 run.py --profiles 的输入。

## 分步运行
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
可选扫描变量 eds、rsus、bandwidth、batch、lr、alpha、norm、phi。报告多个独立种子时，使用 run.py --seed 并保留每次输出。不要把同一轮不同任务当作独立训练。默认对比只跑一个种子。tests.py 包括随机有向图全枚举对照和两设备容量穷举对照。首次下载模型如有下载提示请将终端提示和 JSON 分开。没有网络时可运行单元测试、run.py 和不带权重的 tiny 模型。

## 从论文到代码

|论文模块|实现与边界|
|---|---|
|图 1–3，Algorithm 1|partition.py 以单输出层 DAG 为输入。blocks 按拓扑顺序优先选第一个完整汇合，链长/块大小上限默认 6，属于重建规则。dabp 枚举前驱闭合集，保留两个端点，按集合去重。超过 18 个并行候选会报错。视觉模型使用人工阶段分组，未自动提取六个完整计算图。|
|图 4–5，Algorithm 2|privacy.py 双生成器与双判别器，LSGAN、双向 L1 和下游 KL，系数 10、1。目标域假设为打乱后加噪的特征，噪声标准差 0.05–0.25 是重建参数。前向生成器为条件残差卷积。bridge.py 计算式 (18)，不把 KL 当成攻击概率。|
|图 6，Algorithm 3|agents.py 实现 dueling、Double-DQN、双状态掩码、Boltzmann 退火、PER、Adam、每 10 次更新同步。重放容量 3000，α=.6，β=.4，γ=.9，批量 128。部署显式设温度 .01。|
|图 7，表 II–III|environment.py 和 mobility.py 支持合成或 SUMO FCD 轨迹。SUMO 示例是规则路网，未采用论文 OSM 路段。未复现真实容器集群。|
|图 8–10，表 V|privacy.py 每种方法单独训练反卷积和编码器解码器，输出 PSNR、SSIM、可选 LPIPS。metrics.py 计算标签攻击成功率、分类准确率和单 IoU 全点插值 mAP。需外部预测和标签。clipped_noise 只是裁剪加噪对照，未校准 DP 预算。|
|图 11、15|vision.py 计时和切分一致性检查。模型名 alexnet、vgg16、inception_v3、vit_l_16、mobilenet_v3_large、yolov2。前五者来自 torchvision，YOLOv2 是独立结构，需匹配的 state_dict，输出原始检测头，无框解码和 NMS。ViT 令牌需要另接 IR 适配器。未测量五种设备的功耗、下载时间及并发吞吐。|
|图 12–14|experiments.py 含超参数、归一化、非支配点与理想点、2–5 ED 各 15 个种子的单时隙精确容量 DP。oracle 模式对比顺序贪心，未测学习策略对原稿最优解的差距。|
|图 16–19、表 IV|支持设备、RSU 和带宽扫描，以及调度器消融。ALI、AEI、最小时延、虚拟队列、PPO、离散 SAC 是通用控制组，未完整复刻引用论文的压缩、冷启动或队列策略。DALP、AMSAC 及论文级模块替代尚无原协议。未重建所有原始图表。|

## 演示设定及数据接口

- 默认 8 块分叉图的 local_s、generator_s、mbit、remaining_gc、pld 都是合成参数。替换时提供按边界排序的 JSON 数组，首个全远程，末个全本地。时间秒、数据 Mbit、剩余负载 Gcycle，pld 为五个数。若已知 dfc 和 kl_an，运行 python bridge.py input.json > profiles.json 再传 --profiles。pipeline 演示以 CPU 后缀秒数乘假定的 20 GHz 换算模拟负载，不能当作指令计数。
- 单智能体在一个时隙固定信道和队列快照，按设备顺序决策并扣减容量。每设备一次更新、折扣一次，奖励为负单任务成本，汇总报每时隙成本。不同于一次输出整组多车动作。仅支持每车每时隙一个任务。10 档含零，0 档只用于 CDC 或全本地。无覆盖仍允许全本地，无动作时记失败和单位成本，跳过该训练样本；上一状态空后继不自举。无上传时不算攻击成功率。默认生成器 5 W、终端 2 W、云 100 GHz、等待时间随机，示例轨迹使用下一帧作理想预测。训练与测试种子分离，使用外部轨迹时共用轨迹。--norm 是给定量级的缩放。TP 是按请求到达率计数，非饱和服务吞吐。
- 传入 --folder 时要求 ImageFolder 类目录，目前只取排序前 128 张，按顺序切分约 60% 训练、1 张验证、剩余测试。默认使用 astronaut、coffee、rocket 三张图各一张，仅检验链路。正式实验必须改成按身份或相机隔离的多样本划分并使用有授权的图像、标签、检测框和训练好的任务模型。预训练分类权重对应 ImageNet。当前合成验证不提供任何正式隐私保证。
- 宿主实测环境见 versions.txt。未包含论文 PDF、用户信息、第三方权重或受限数据。发布前应核实名称、数据许可、代码许可和匿名评审要求。

## 公开来源
- [VeRi](https://github.com/VehicleReId/VeRi) · [论文](https://doi.org/10.1109/ICME.2016.7553002)
- [torchvision](https://github.com/pytorch/vision) · [Darknet YOLOv2 配置](https://github.com/pjreddie/darknet/blob/master/cfg/yolov2.cfg)
- [CycleGAN](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) · [SIMBA](https://github.com/aidecentralized/InferenceBenchmark) · [协同反演研究](https://github.com/zechenghe/Inverse_Collaborative_Inference)
- [Eclipse SUMO](https://github.com/eclipse-sumo/sumo) · [PER](https://arxiv.org/abs/1511.05952) · [参考 Rainbow](https://github.com/Kaixhin/Rainbow)
- 上列项目用作数据入口、依赖或方法参考。未复制其仓库。各项目条款以原站为准。
