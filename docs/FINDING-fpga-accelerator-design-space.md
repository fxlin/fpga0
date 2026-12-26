# OmniPU 设计思路（一）｜推理硬件的技术路线

2026 年 12 月 21 日 · 讨论稿 · [候选模型与负载](../workloads/2026-12-21/README.md#parameters) · [U50 与 U55C 板卡资料](../OmniPU-TODO-2026-12-20.md#cards)

original authored by rongxiang

**同一张 U55C 可以承载可编程推理处理器，也可以承载为某个模型生成的专用电路。** 对 OmniPU 来说，一个重要的分界是换模型时能否沿用原有 FPGA 配置文件（位流），只更新程序和权重。

GPU、NPU、LPU 描述处理器的执行方式。FPGA 和专用集成电路（ASIC）是实现载体。模型专用硬件（model-specific hardware）描述电路为特定模型固定了哪些计算和数据通路。这三个维度可以组合。

## 推理硬件路线对照

表中“换模型”指计算结构发生变化。若只更新同形状、同格式的外置权重，通常重新加载权重即可。各路线按主要设计方式归类，行序不代表性能排名。

| 路线 | 硬件固定了什么 | 换模型时要改什么 | 适用场景与主要代价 | 代表论文或文档 |
|---|---|---|---|---|
| **现成 GPU** | 并行线程执行核心、矩阵单元和存储系统 | 更换模型和算子实现，按需重建推理引擎 | 适合模型频繁更新、批量多变的服务。小批量时要关注访存和调度开销 | [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) · [TensorRT 执行机制](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html) |
| **现成 NPU／TPU** | 面向神经网络的矩阵阵列、向量单元和片上存储 | 把计算图编译为目标程序。新算子可能要分解或补充实现 | 多个模型复用同一芯片。矩阵形状与算子覆盖影响利用率 | [Google TPU 论文](https://research.google/pubs/in-datacenter-performance-analysis-of-a-tensor-processing-unit/) · [TPU 架构](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) |
| **现成 LPU（Groq）** | 流式执行单元和片上存储，编译器安排计算、搬运和同步时序 | 重新编译执行计划，必要时调整跨芯片分工 | 适合关注逐 token 延迟及其波动的服务。片上容量和跨芯片通信影响扩展成本 | [Groq TSP 论文](https://doi.org/10.1109/ISCA45697.2020.00023) · [Groq 3 LPU 架构](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/) |
| **FPGA 上的软 GPU** | 用 FPGA 逻辑实现 GPU 指令、线程组调度和执行核心 | 编译新的并行程序。改变处理器本身才需重新生成硬件 | 适合研究 GPU 架构和编译器。线程调度、寄存器和缓存会占用可编程逻辑 | [Vortex 论文](https://arxiv.org/abs/2110.10857) · [RISC-V 软 GPU 工程](https://github.com/vortexgpgpu/vortex) |
| **FPGA 上的软 NPU／DPU** | 可编程张量处理器，多种网络共用算子和存储接口 | 支持范围内只换指令和权重。超出范围时扩展算子或修改硬件 | 适合同一板卡切换网络。通用算子和控制逻辑需要预留资源 | [Microsoft Brainwave](https://www.microsoft.com/en-us/research/publication/serving-dnns-real-time-datacenter-scale-project-brainwave/) · [AMD DPU](https://docs.amd.com/r/3.0-English/ug1414-vitis-ai/Deep-Learning-Processor-Unit) |
| **FPGA 上的类 LPU** | 固定矩阵、向量和搬运单元，由编译器事先排好并行指令和数据到达时序 | 重新生成指令表和存储布局。并行宽度或互连不够时修改硬件 | 适合研究可预测的执行延迟。动态长度、分支和外存停顿会增加调度难度 | [LPULite 开源原型](https://github.com/frankenstein-v1/LPULite) 仅演示单层 MicroGPT |
| **FPGA 可编程 Transformer 加速器** | 面向注意力和前馈网络的矩阵、向量与搬运单元 | 改内核和任务序列。需要新增数据通路时再改电路 | 多款语言模型共用硬件。需同时维护内核、调度器和算子接口 | [Redwood 第 II–III 节](https://arxiv.org/pdf/2608.26418#page=2) · [FlightLLM](https://arxiv.org/abs/2401.03868) |
| **FPGA 模型专用，按块生成** | 为重复出现的计算块定制缓存、并行度和算子连接。各层轮流使用该电路 | 形状或算子组合超出设计范围时，重新生成电路并布局布线 | 适合有重复层的语音塔、视觉塔和语言模型。减少中间数据回写，仍需逐层提供权重 | [StreamTensor 第 6 节](https://arxiv.org/html/2509.13694v1#S6)（U55C 实测） |
| **FPGA 模型专用，按整网生成** | 给多层分配各自的计算单元，直接连接成流水线 | 网络拓扑或并行度变化通常要重新综合。外置权重可独立更新 | 适合结构稳定、资源容许展开的量化网络。最慢的流水级限制吞吐，展开更多层会占用更多资源 | [AMD FINN](https://xilinx.github.io/finn/) · [外置权重机制](https://finn.readthedocs.io/en/latest/faq.html) · [HG-PIPE 视觉流水线](https://arxiv.org/abs/2407.17879) |
| **模型专用 ASIC** | 将部分或全部基础权重和结构做进芯片，可保留可编程后端或微调空间 | 改动已固化的基础权重需要重新制造对应芯片 | 适合长期稳定、大规模部署的模型。减少外部权重搬运，换代需承担制造成本 | [FixyNN](https://arxiv.org/abs/1902.11128) · [Taalas HC1](https://taalas.com/products/) · [HC1 架构访谈](https://www.eetimes.com/taalas-specializes-to-extremes-for-extraordinary-token-speed/) |

**术语说明**　用 FPGA 逻辑搭出可编程处理器，再把模型编译到这个处理器上运行，这种设计常称为 [FPGA overlay](https://arxiv.org/abs/1807.06434)。这里的 DPU 指 AMD 深度学习处理器。“类 LPU”指借鉴 Groq 的静态调度思路，与可编程 NPU 可以重叠。

## 推理硬件的专用化级别（L0–L4）

OmniPU 以现成 GPU/NPU（L0）为比较基线，按模型执行逻辑和权重在电路中的固化程度，将 FPGA 设计划分为 L1–L4。分级用于比较架构，不代表性能排名。同一模型的不同模块可以采用不同级别。

| 比较项 | Level 0 | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|---|
| 架构 | 现成 GPU/NPU | Redwood 类 | 模型专用控制器 | 模型专用数据流 | 权重专用电路 |
| 计算资源 | 共享 | 共享 | 共享 | 部分或全部独立 | 针对权重定制 |
| Model Instruction | 需要 | 需要 | 可消除 | 可消除 | 可消除 |
| Weight Memory | 需要 | 需要 | 需要 | 需要 | 可消除 |
| 外部权重带宽 | 需要 | 需要 | 需要 | 视存储方案而定 | 可消除 |
| 更换权重 | 加载数据 | 加载数据 | 加载数据 | 加载数据或重新配置 | 重新综合或生成配置 |
| 主要优化对象 | 多模型适配与算子吞吐 | 通用执行效率 | 控制开销 | 数据搬运与并行度 | 权重访存与计算本身 |

表中 Model Instruction 指描述模型算子执行顺序的指令，Weight Memory 指独立存放权重的存储器。L0–L2 按权重存放在外部存储器的典型部署填写。若权重能全部驻留片上，推理时也可省去外部权重读取。

### 代表论文与技术级别

| 论文 | 年份 | 技术级别 | 计算资源 | Model Instruction | Model Weight | 验证模型 |
|---|---|---|---|---|---|---|
| [Redwood](https://arxiv.org/abs/2608.26418) | 2026 | **L1** | 可编程 Tile 阵列 | 需要 | 外部 DRAM | Qwen3-0.6B |
| [FlightLLM](https://arxiv.org/abs/2401.03868) | 2024 | **L1** | 可配置矩阵引擎、SFU | 需要 | 外部 HBM | Llama2-7B、OPT-6.7B |
| [FlexLLM](https://arxiv.org/abs/2601.15710) | 2026 | **L2–L3** | 共享计算阵列与专用流水线结合 | 定制硬件控制 | 外部 HBM | Llama3.2-1B |
| [StreamTensor](https://arxiv.org/abs/2509.13694) | 2025 | **L3** | 完整 Transformer Block 流水线 | Block 内由数据流控制 | 外部 HBM | GPT-2、Qwen、Llama、Gemma |
| [FINN](https://arxiv.org/abs/1612.07119) | 2017 | **L3** | 逐层定制计算单元 | 数据流控制 | 片上 Memory | BNN、CNN、MLP |
| [HG-PIPE](https://arxiv.org/abs/2407.17879) | 2024 | **L3** | 全模型空间流水线 | 数据流控制 | 片上 ROM | DeiT-Tiny |
| [Unrolling Ternary Neural Networks](https://arxiv.org/abs/1909.04509) | 2019 | **L3–L4** | 权重专用加法树 | 数据流控制 | 部分编码为电路 | VGG 风格 CNN（CIFAR-10） |

区分 L3 和 L4 时，关键在于推理时是否还要读取权重。[HG-PIPE](https://arxiv.org/html/2407.17879v1#S4.SS2) 的静态矩阵乘法从片上 ROM 读取权重。[Unrolling Ternary Neural Networks](https://arxiv.org/pdf/1909.04509#page=9) 把卷积层的三值权重编码进加减法树和布线，全连接层仍从片上 ROM 读取权重。

### 代表论文的开源情况与代码地址

| 论文 | 级别 | 开源情况 | 公开内容 | License | 代码地址 |
|---|---|---|---|---|---|
| Redwood | L1 | ❌ 未找到 | 论文、架构说明 | — | [官方介绍](https://architectlabs.com/blog/redwood) |
| FlightLLM | L1 | 🟡 部分公开 | ISA、指令生成器、性能模拟器、Bitstream | MIT（复现材料） | [GitHub](https://github.com/FlightLLM/flightllm_test_demo) |
| **FlexLLM** | L2–L3 | 🟢 硬件源码公开 | HLS、计算模块、完整模型设计、Host、Bitstream | 未明确 | [GitHub](https://github.com/Crazy-James26/FlexLLM) |
| StreamTensor | L3 | ❌ 暂不可访问 | 编译器 API、MLIR Dialect 文档 | — | [官方文档](https://hanchenye.com/streamtensor/) |
| **FINN** | L3 | 🟢 开源 | 编译器、硬件模块库、设计生成工具 | BSD-3-Clause | [GitHub](https://github.com/Xilinx/finn) |
| **HG-PIPE** | L3 | 🟢 开源 | HLS、SpinalHDL、模型权重、仿真和综合脚本 | MIT | [GitHub](https://github.com/hguq/HG-PIPE) |
| **Unrolling Ternary Neural Networks** | L3–L4 | 🟢 开源 | Chisel、Verilog、权重电路生成器 | GPL-3.0 | [GitHub](https://github.com/da-steve101/binary_connect_cifar) |

## 对 OmniPU 的意义

以 [Qwen3-0.6B 的 28 层解码器](../workloads/2026-12-21/README.md#slm)为例。按 Redwood 的做法，程序把每层拆成板上执行的任务。按 StreamTensor 的做法，可以把一个 Transformer 块做成融合电路，依次加载 28 层权重。两者都能复用硬件，关键差别在于**有多少算子间的数据流由程序安排，有多少由电路连接确定**。

**第一轮建议比较可编程 Transformer 和按块生成的专用电路。** U50 用来验证功能，U55C 作为部署目标，GPU 提供同模型服务基线。StreamTensor 已在 U55C 上验证融合块复用，Redwood Nano 的实测平台为 [Versal VPK180](https://arxiv.org/pdf/2608.26418#page=3)。两篇论文没有在相同条件下直接比较这两条路线。

同模型对照应固定精度、输入输出长度和并发，比较端到端延迟、每次合格请求的能耗和满足质量门槛的吞吐。AI Agent 可以辅助任一路线的生成和验证。评估开发效率时，另记适配第二个模型的人工工时、重新编译次数和总耗时。
