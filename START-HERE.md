# PLCIS 运行指南

调度与设备计时使用 [TensorFlow 入口](tf20/README.md)。在独立环境中执行 `python -m tf20.run --preset quick_test` 检查流程。正式运行需要提供分割性能数据。

## 硬件测试流程

1. **准备设备。** 在树莓派 3B+、4B 上选择 CPU。在 Jetson Nano、Orin Nano、Orin NX 和服务器上，按实际运行环境选择 CPU 或 GPU。为每台设备建立独立输出目录，记录功耗模式、模型、分割边界和精度。
2. **准备输入。** 使用同一张留出图像，提前保存预处理输入、分割点输出和受保护的中间表示。输入采用 NHWC 格式的 float32 数组，单任务测试将批量设为 1。计时脚本只输出指标。
3. **车端计时。** 分别加载 DNN 前段模型与该分割点对应的生成器权重，按照调度动作设置噪声强度。示例预热 5 次，再计时 100 次。可选接入以微瓦为单位的功率传感器。
4. **边缘端或云端计时。** 将受保护的中间表示和对应后段模型传到执行节点，单独测量剩余推理时延。网络传输、排队和调度耗时需要分别记录。
5. **整理结果。** 保存 JSON 中的平均、中位和 P95 时延。将车端前段和生成器平均时延从毫秒换算为秒，分别填入 `local_s` 和 `generator_s`。能耗字段 `rail_mj_per_call` 包含传感器所在电路的背景能耗。无传感器时保留空值。

[逐步执行命令与输入格式](tf20/README.md#hardware-workflow)

## PyTorch 扩展实验

推荐 Windows 64 位 Python 3.12。解压后在可写目录使用，避免从压缩包内直接运行。

**独立运行**。双击 Start-Windows.cmd。在当前文件夹中创建 .venv 并从 pip 安装依赖，执行 13 个测试，运行分割对照、60 个单时隙实例、组件消融、两层小型隐私实验和本机计时。结果放在 results 下新建的 local_ 开头的目录。首次需联网。无需 GitHub 登录。

**已有 Git 副本**。在仓库根目录运行 `git status` 确认当前分支为 main 且工作区干净，再运行 `git pull --ff-only`。如有本地修改，请先备份。使用 GitHub 下载的 ZIP 时，请解压到独立目录。

## 实验入口

在项目目录打开终端，Windows 下将 python 换为 .venv\Scripts\python.exe。Linux 下先安装 requirements.txt。下列命令均可单独运行。相同输出路径会覆盖同名结果，做新实验请指定不同 --out。

- python study.py --study all --out results/run01
- python study.py --study optimality_gap --seeds 7 11 21 --out results/gaps
- python study.py --study ablation --profiles measured.json --out results/ablation
- python study.py --study throughput --suite models.json --out results/devices
- python rq2.py --splits 2 4 --epochs 5 --out results/privacy01
- python rq2.py --model vgg16 --manifest index.csv --splits 5 10 --lpips --out results/vgg
- python rq2.py --boxes predictions.json --out results/detection
- python -m hardware.measure --platform Jetson --device cuda --model mobilenet_v3_large --split 5 --count 100
- python -m hardware.measure --rail /实际路径/power1_input --generator results/privacy/tiny_2.pt

## 实际覆盖范围

|任务|输入和边界|
|---|---|
|分割对照|DABP 对照拓扑前缀。未把前缀方法标作 DALP 或 AMSAC。|
|隐私与任务性能|rq2.py 输出逐层原始、Gaussian、裁剪加噪、Cycle 和五档 AN 的两个攻击结果。裁剪加噪没有正式 DP 保证。无标签不填分类和攻击成功率。带标签时 PL 是 IR 池化特征最近类中心攻击，需按原方案核对。两行重建方法共享同一 PL。分类默认 ImageNet 头，标签必须匹配。检测 mAP@0.5 需外部框预测，未训练 YOLOv2。|
|图 11|计时默认使用随机输入与随机权重，--generator 可加载匹配层的权重。--url 使用提供的 HTTPS 模型地址计下载时间。--rail 读取微瓦传感器，对时间积分，无传感器能耗为 null。下载仅测一次，建议另用外接功率计。|
|敏感性与最优性|含学习曲线、优先级、批量、学习率、归一化、温度采样的 SAPER 对单时隙容量精确解和多方法权重扫描。敏感性实验 同预算，快速配置若步数不足将增加轮次，实际配置在 JSONL。最优性差距实验 若不可行会记 valid=false。未证明长期策略最优。|
|性能与网络条件|--suite 接入多设备文件。默认单合成场景，TP 是完成任务/仿真秒，网络规模实验 可扫描 RSU、ED、固定 SNR，带宽实验 使用 MHz。隐私实验 不凭 KL 推算攻击成功率，只有实际输入含 leakage 时才算传输条件下的均值。ALI 无上传时空值。|
|组件消融|五个配置。合成模式为前缀、固定隐私档、D3QN、组合及完整方法。实测模式需要每个非全本地配置提供 cycle 对象，含独立测量的 generator_s、五档 pld 以及可选 leakage、ssim。缺失值不得沿用 AN 测量。|

## 数据格式
- index.csv 表头 path,split,label。路径相对清单，split 取 train、val、test，当前小批协议只有一张验证图。标签为从 0 开始的实际类别编号，闭集攻击要求测试类别在训练集中出现。不可将车辆 ID 当成 ImageNet 类别。应在样本清单中预先隔离数据。
- predictions.json 使用 {"gt":[[0,1,0,0,10,10]],"pred":{"raw":[[0,1,0,0,10,10,0.9]]}}，依次是图像编号、类、xyxy、预测置信度。该格式示意不含实测数据。
- models.json 是设备与模型组合到文件的映射，例如 {"MobileNet_CPU":"examples/mobile_profiles.json"}。路径相对运行目录。实测文件参照该示例，local 为有序整数节点，pld、leakage、ssim 分别为五档数值，后两项缺失则留空。每个报告的 PL/SSIM 是按选择频率加权的离线分数。不可当作在线真实攻击日志。
- configs/quick.json 仅测试链路。configs/long.json 采用 800 轮、100 时隙、每时隙逐设备推理。该配置是独立试验预设。论文表 III 为 1000 轮、H=200，表 II 的评估时域为 100 个时隙。多次实验请记录独立种子。
- examples/ 仍含旧版 greedy 与 oracle 对照。新最优性差距实验 使用 study.py，旧版 experiments.py 沿用原定义。results/ 中的打包输出均为流程检查。[论文实验数据](paper/) 收录从论文提取的表格及图中数值，原始 TensorFlow 源码与设备采样日志未提供。
