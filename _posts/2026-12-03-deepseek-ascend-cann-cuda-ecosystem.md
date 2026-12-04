---
layout: post
title: "DeepSeek 的双后端怎么做出来：昇腾 950DT、CANN 与 CUDA"
date: 2026-12-03 23:00:00 +0800
permalink: /2026/12/03/deepseek-ascend-cann-cuda-ecosystem/
categories: [AI, 软件工程]
tags: [架构设计, 工程实践, 深度学习, LLM]
excerpt: "同一个 DeepSeek V4.1-Flash，怎样分别走上 NVIDIA SM100 和昇腾 950DT？从模型报告、提交和算子代码读出 CANN 与 CUDA 的真实分工，再谈生态差距。"
image: "/assets/images/research/20261203/deepseek-ascend-ecosystem/dual-backend-atlas-v1.jpg"
cover_image: "/assets/images/covers/ai-dev-tools.jpg"
---

## 引言

把 DeepInfer 的编译目标从 NVIDIA 改成昇腾，Python 代码里仍然可以写 `import deep_gemm`。但如果把 NVIDIA 路径上的 FP8 缩放张量原样塞给昇腾内核，函数名没变，数据已经不对了。昇腾实现把 K 方向相邻的两个 UE8M0 缩放因子打包成一个 `int16`，再按 MN-major 排布。这个细节比“国产算力适配成功”更有说明力：**这次迁过去的是模型和上层接口，不是 CUDA 二进制，更不是一整套服务可以原封不动迁走。** <cite>[1]</cite><cite>[2]</cite>

这篇文章把公开材料分成三批：9 月 17 日的 V4.1-Flash 模型技术报告，10 月 17 日的 `-1017` 权重更新，以及 DeepInfer 11 月 28 日列在更新日志、12 月 1 日公开提交的推理优化。12 月 2 日还有一次昇腾初始化修正。它们回答的是模型怎么设计、目前用哪份权重、算子怎么部署三个不同的问题。这里以 **12 月 3 日**为观察截面；本文能核实的这条模型线的最新完整架构报告仍是 9 月的 V4.1-Flash，工程上用更新的 DeepInfer 部署问答和代码补齐。12 月的系统性风险政策也不是新模型报告。<cite>[3]</cite><cite>[4]</cite><cite>[5]</cite><cite>[6]</cite>

## 模型报告里，什么值得先看

V4.1-Flash 报告列出 552B 主干参数、另有 196B Engram 参数，最长上下文 100 万 token；单 token 激活量在 prefill 约 8B、decode 约 16B。总参数量关系到权重怎么放，激活参数量关系到每一阶段做多少工作，两者不能互替，也不能直接算出在线服务显存。<cite>[3]</cite>

**CED 把长输入的主工作留在下半层。** 普通逐层 prefill 从每层自己的隐藏状态生成该层 KV。V4.1 的全局注意力不同：上半部分需要新建全局 KV 的层，可从中点隐藏状态出发，用各自投影权重生成，不必为整段输入完整跑一遍上半层。这个变化不适用于所有局部状态：滑窗注意力仍有逐层状态，解码器用有限后缀回放近似补上。因而是长序列下少做大段 prefill，并不是所有输入首字延迟都直接减半。<cite>[3]</cite>

**CSA2 把“缓存内容”和“选哪一段缓存”拆成两件事。** Full 层生成主 KV 和索引；Reindex 层复用主 KV 和索引键，但重新打分挑 Top-K；Reuse 层连选出的下标也沿用。三种层仍然各自产生当前 query 和局部滑窗 KV。解码时，较早的 Full 层为后续重打分层筛出候选池，后者不必每次扫遍全历史。再加上 FP4 主 KV，论文给出的 **890 B/token** 是常驻 HBM 的全局 KV，约为前代 V4-Flash 的四分之一；同长的持久化缓存约为八分之一，另有滑窗近似回放贡献。890 B × 100 万约 **0.89 GB**，只是按论文口径计算的一条序列的全局缓存载荷，不含模型权重、滑窗驻留、工作区、分配器余量、批量与副本。也不是说注意力全过程都以 FP4 计算。<cite>[3]</cite>

两个设计直接改了负载形状：prefill 要少做重复工作，decode 要在很短的每步里搬缓存、找 Top-K、调度专家并做验证。**移植时真正要对齐的，不只是模型文件，还包括这些张量在哪、按什么布局存、什么时候跨卡。** <cite>[3]</cite><cite>[6]</cite>

## 从 DeepInfer 的构建脚本往下读

<figure class="research-figure">
  <img src="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/dual-backend-atlas-v1.jpg' | relative_url }}" alt="DeepSeek V4.1 Flash 与 DeepInfer 分到两条后端路径：NVIDIA 的 DeepGEMM、DeepEP 与 CUDA/NCCL，以及昇腾的 DeepGEMM-Ascend、DeepEP-Ascend 与 CANN/HCCL。" style="width:100%;height:auto;" loading="lazy" decoding="async">
  <figcaption>双后端生态拼图（AI 生成，依据已核对的代码结构）。上层是同一模型和推理引擎，下面是两套不同的算子、工具链与硬件。图中同层并列组件不代表每个推理请求都调用它们；GE、TorchNPU、CUTLASS、Nsight 等属于生态配套。两个芯片图形仅示意，不代表实物封装或性能。</figcaption>
</figure>

我以 `68f0edb` 的 DeepInfer 为切片。它的构建脚本不是把同一份源码分别交给两个编译器：`DeepSelect` 和 `FlashMLA` 在共享仓库里按目标选择实现；`DeepGEMM` 和 `DeepEP` 直接换成对应的 Ascend 实现，却安装成相同的 Python 包名。上层可以少写条件分支，构建产物和运行环境仍要分开锁定。固定的版本关系，比几个项目主页都写着“支持昇腾”更有说服力。<cite>[1]</cite>

| 模型路径 | 对应代码 | 这份代码证明什么 |
| --- | --- | --- |
| 稀疏候选打分、Top-K 与注意力 | DeepGEMM 的 MQA logits、DeepSelect、FlashMLA；后两者在引擎脚本中显式选 CUDA 或 Ascend | MQA logits 给候选打分，DeepSelect 选下标，FlashMLA 消费相应 KV/索引。DeepSelect 也用于采样，两个后端的 dtype、返回索引和排序支持要按接口检查。<cite>[1]</cite><cite>[7]</cite><cite>[8]</cite> |
| 专家低精度计算与融合 | DeepGEMM / DeepGEMM-Ascend，后者固定至 `fd5d22d` | 昇腾走 MAD 矩阵指令和分形布局，处理 BF16、FP8、FP4 与 MegaMoE。部分算子使用 CANN 的 ACLNN 作参考；CANN 9.3、毕昇编译器和动态库仍是依赖，不是无条件的二进制兼容。<cite>[1]</cite><cite>[2]</cite> |
| 专家并行 | DeepEP `091d508` / DeepEP-Ascend `f5ea304` | dispatch 把 token 发往被选中的专家，combine 汇回结果。NVIDIA 端的这份 V2 代码走 NCCL Gin；Ascend 端复用 EPBuffer 接口，在设备侧使用 HCOMM、UBMEM、URMA，由 DeepJIT 调用毕昇编译。API 对齐不意味着支持组合或拓扑一致。<cite>[9]</cite><cite>[10]</cite> |
| 逐步推理和调度 | DeepInfer、手写内核、TileLang 后端；DSpark 草稿与验证 | 异步调度、候选验证、批不变和确定性采样能在已支持条件下运行。源码里 CUDA、Ascend 分别有专用 kernel；公开引擎是离线版本，不包含完整的线上编排。<cite>[1]</cite><cite>[5]</cite><cite>[6]</cite> |

FlashMLA 的昇腾报告里有个我喜欢的例子：稀疏索引使 KV 不是连续地读，Cube 又要求特定矩阵布局。团队没有把 CUDA 的访存流程逐句翻译，而是让 KV 先到向量侧 UB，做 ND→NZ 转换，再送入 L1；用一个 Cube 配两个 Vector，分摊拷贝发射、反量化、softmax 等开销，并把一个 token 的低精度数据和 scale 放一起，减少搬运请求。11 月后又加入融合的归一化／旋转位置编码／稀疏注意力／反向旋转／转换路径，具体是否启用由模型和算子配置决定。这才是硬件利用率靠什么起来的。换成另一种访存队列或矩阵指令，同一个注意力公式仍得重新排流水。<cite>[8]</cite><cite>[11]</cite>

服务侧则别只看算子。部署问答描述了视觉编码、prefill、decode 分离，并为长寿命全局 KV 配了单独存储。厂商公开的是离线引擎，线上长周期 KV 管理、阶段拆分和各 DP 副本的负载均衡没有完整交付。还有一个很实际的反例：该版 DeepInfer 问答称 NVIDIA 路径能把 Engram 表放主机内存，通过 RDMA 预取，昇腾路径在该实现里仍放 NPU 内存。华为自己的 CANN recipe 报告却展示了另一条使用灵衢 UB 的主机卸载路线。两个结论不矛盾：**同一硬件，两个引擎、两份部署证据。** 不能把华为示例的能力勾选到当前 DeepInfer 上。<cite>[5]</cite><cite>[6]</cite><cite>[12]</cite>

## 华为补的是哪几层

我把昇腾生态拆成几层看：AscendCL/runtime 管设备、内存、stream/event 与提交；GE 做图编译、融合、内存复用和多流执行；Ascend C 和毕昇是写、编译设备算子的路径；`ops-transformer` 提供稀疏注意力、索引和 MoE 一类可调用算子；HCCL 做集合通信，HCOMM 提供更底层的通信能力，HIXL 面向集群中的单边点对点传输。再往上看，TorchNPU、vLLM-Ascend 和华为的部署 recipe 给不同框架提供接入。它们是生态层次，不是 DeepInfer 每次请求都要串行调用的五个组件。<cite>[12]</cite><cite>[13]</cite><cite>[14]</cite><cite>[15]</cite><cite>[16]</cite><cite>[17]</cite>

`ops-transformer` 的发布记录能看到昇腾 A5 针对 DeepSeek V4 的稀疏 FlashMLA、混合量化、LightningIndexer 和部分反向算子，证明这些接口确实在库里有实现；**不证明 DeepInfer 就调用其中同名的算子**，也不证明完整训练等价。软件版本也不能只写一个“大版本没问题”：DeepInfer 公布的是 Ascend 950、aarch64 主机与 CANN 9.3；昇腾社区公开过 9.3.0-beta.1，DeepEP-Ascend README 里那组独立通信跑分却是 CANN 9.2.0 加指定 PoC HDK。复现时要分别固定固件／驱动、CANN、框架、算子 commit，还要核对所在互联域。<cite>[5]</cite><cite>[10]</cite><cite>[14]</cite><cite>[18]</cite>

算子名一样也可能让人误判。华为 V4.1 recipe 用 `kernel_config` 选两种 MegaMoE。报告中的 Ascend C 路径把激活动态量化、专家计算和分发回收放进一个融合算子，路由打分与选专家在外；它的配置只在 prefill 启用 MegaMoE，decode 仍分开做 dispatch、分组矩阵乘和 combine。另一种 DeepGEMM 路径要求上游先量化输入，权重也要重排。换的不是菜单上的一行，而是**融合边界、传递的张量格式，以及哪个阶段真正能走这条路径**。<cite>[12]</cite>

另一个更能说明生态难点的材料是 TorchTitan-NPU 的 PR #1456。CP（沿上下文拆分序列）中，all-to-all 的分片长度随 batch 变化，Inductor/Dynamo 会因具体值反复编译；某些 rank 在激活重算时跳过通信还会卡住整个组。补丁保留符号长度，隔离不同层的编译缓存，并让各 rank 一致参与通信。作者用 **8 张 950DT、缩小的 40 层／16 专家配置**做了 20 步对照，损失与梯度范数通过它给出的阈值。这份 PR 能说明动态图、长上下文和分布式编译的一个实际问题得到了修复，不能拿来证明完整 V4.1 的持续训练、收敛或和 CUDA 的速度对比。<cite>[19]</cite>

## CANN 和 CUDA，差距应该怎么量

CUDA 的对照对象应该是一整条路径：CUDA Runtime、NVCC/PTX、cuBLASLt/CUTLASS、NCCL、Nsight，再加上框架适配；不是拿 CANN 整个平台跟 CUDA C++ 语法比。CUDA 13.5 的工具链、Blackwell 专用内核与 NCCL 设备侧通信都有公开版本文档，能明确区分 ABI、设备能力和拓扑要求。CUDA 自己也不是一次编译到处跑：H100 是 SM90，RTX 5080 是 SM120，B200 才是这里取作例子的 SM100；固定的 DeepInfer 不是给每张 CUDA 卡背书。<cite>[5]</cite><cite>[20]</cite><cite>[21]</cite><cite>[22]</cite><cite>[23]</cite>

| 要解决的问题 | CUDA 生态 | CANN／昇腾 | 我的看法 |
| --- | --- | --- | --- |
| 把某一前沿模型跑快 | SM100 上有成熟的矩阵计算、专家通信与调优语言；不少高性能路径同样绑定特定 SM | 950DT 上 DeepInfer 有专门的注意力、Top-K、MoE 与通信优化，不只是 CPU fallback 或功能性移植 | 对这个模型，能讨论的是两条已公开的原生推理路线，而不是“支持”和“不支持”的区别。<cite>[5]</cite><cite>[8]</cite><cite>[21]</cite> |
| 把路径迁到不同设备与项目 | 有清楚的 Compute Capability／PTX／cubin 边界，库和调试材料较多；架构特化仍要验 | 可以查源码、替换部分组件、用 Ascend C 和工具分析；各卡型、CANN 与驱动、设备算子组合要查配套 | API 名称一致是开始。从代码迁过去到性能、稳定性和交付都能复现，中间还有距离。<cite>[2]</cite><cite>[13]</cite><cite>[18]</cite><cite>[20]</cite> |
| 通信与生产运维 | NCCL 设备 API 与 NVLink/RDMA 的路径有明确文档，但跨域调优也依赖拓扑 | HCCL/HCOMM 与超节点组合、URMA 和通信算子为国产集群提供实际路线；相关后端仍有功能边界 | 单域 EP 搬得快，不等于跨域、容错与滚动升级做得同样好；DeepEP-Ascend 的混合域及图捕获限制也不能外推成整个 CANN 的限制。<cite>[9]</cite><cite>[10]</cite><cite>[15]</cite><cite>[22]</cite> |
| 服务端可替换性 | 若团队已用 CUDA 版框架，改动较少；但特化后的 kernel、权重布局和网络配置都会形成绑定 | 受控的硬件、CANN、框架与模型版本内，可以争取本地适配与第二条供给路径；前提是能拿到真实拓扑和支持 | 我会用同一个 API 合同与验收指标，允许内部用两套最优实现。追求同一个二进制，反而会挡住两边发挥。<cite>[1]</cite><cite>[5]</cite><cite>[12]</cite><cite>[17]</cite> |

先别从图里读一个跨平台倍数。DeepInfer 的官方离线预填是 **4 张 SM100 对 8 张 950**，解码都是 64 张设备，都限制在一个 scale-up 域；prefill、decode 分开量。华为 9 月技术材料的 EP32、128K、DSpark 接受率 0.85 下，给出了 5 ms TPOT 对应 2,469 输出 token/s/卡、10 ms 对应 5,102，同样不含服务调度和框架负载均衡。数字可以帮助复现各自场景，不能拼出精度相同的在线流量成本、能耗、训练速度或全平台排名。我没在匹配的两套硬件上实测。<cite>[5]</cite><cite>[12]</cite><cite>[24]</cite>

如果我做选型，会开两张独立成绩单。一张固定同一分词器、权重版本和数值容差，比算子正确性、端到端输出与可迁移成本；另一张允许分别做硬件优化，但固定业务质量底线与请求轨迹。后者把文本／图像、短上下文／长上下文、冷／热缓存分开，报告 p50/p95/p99 首 token 延迟、输出间隔和满足延迟目标的成功请求吞吐，再把空转和失败请求计入每百万合格输出 token 的成本。批不变和固定 seed 先验证**单后端的可重复性**，不能当作两个后端逐 bit 一致的证明。<cite>[5]</cite><cite>[24]</cite>

## 我会押注什么

华为这次最值得关注的，不是某一个算子在指定形状下已经接近硬件上限，而是**模型团队开始把昇腾当成一个要一起设计的后端**：布局、稀疏访存、专家通信和批调度都有专用实现。眼下做特定 DeepSeek 推理、能控制机器和版本的团队，值得把昇腾当作第二条真实可验收的路。要做多模型快速迭代、跨卡代迁移或研究训练，我仍会优先选择有既有工程积累的 CUDA 环境，除非在自己的负载上测到同等的上线稳定性和迁移成本。

我不太相信可以用“落后几年”描述这里的差距。**同一个模型做到两条高性能路径，与工程师换一代设备、换一个模型还能按时上线，是两项完全不同的能力。** 我会盯后者：下个模型上线要不要等新内核，新固件会不会打破旧配置，出了长上下文尾延迟的问题能不能从框架追到通信和内存。几个不同模型连续交付都做到了，我才会把判断从“这条路径已经能用”改成“这个团队可以把它当默认平台”。

## 参考文献

1. DeepSeek-AI，DeepInfer 构建脚本及 vendor 锁定，`68f0edb`，2026-12-02。<https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/scripts/build_vendor.sh>；<https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df/vendor>
2. DeepSeek-AI，DeepGEMM-Ascend，`fd5d22d`，2026-11-26 更新。<https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md>
3. DeepSeek-AI，*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*，arXiv:2609.19969v1，2026-09-17。<https://arxiv.org/html/2609.19969v1>
4. DeepSeek API，V4.1-Flash-1017 更新，2026-10-17。<https://api-docs.deepseek.com/updates/#date-2026-10-17>；[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)。
5. DeepSeek-AI，DeepInfer 性能更新日志标注 2026-11-28，公开代码更新提交 `7008148`，2026-12-01；初始化后续 `68f0edb`，2026-12-02。[性能更新提交](https://github.com/deepseek-ai/DeepInfer/commit/700814822b63fd04b73146b7deb346380cd90351)、[初始化修正](https://github.com/deepseek-ai/DeepInfer/commit/68f0edbe7f273b2465303b014a5b763b0d3643df)、[固定版本 README](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/README.md)。
6. DeepSeek-AI，*DeepSeek V4.1 Flash Inference Deployment Q&A*，2026-12-01 更新。[固定版本部署问答](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md)。
7. DeepSeek-AI，DeepSelect v1.1.0，2026-11-26 更新。<https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/README.md>
8. DeepSeek-AI，FlashMLA 昇腾注意力内核更新，2026-11-26。<https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/README.md>
9. DeepSeek-AI，DeepEP V2.6，DeepInfer 所锁定的 `091d508`，2026-11-27。[固定版本 README](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)。
10. DeepSeek-AI，DeepEP-Ascend V1.1，2026-11-27。[固定版本 README](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/README.md)。
11. DeepSeek-AI，《Ascend Sparse Attention Forward 算法与优化技术简析》，随 2026-09-30 昇腾内核发布。[FlashMLA 技术简析](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/docs/20260930-ascend-prefill-deep-dive-zh.md)。
12. 华为昇腾社区，DeepSeek 昇腾基础组件开源公告，2026-09-30。[公告](https://www.hiascend.com/activities/dynamic-news/796?id=796&lang=zh&pageNo=1&pageSize=10)、[V4.1-Flash CANN 优化技术报告](https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/deepseek_v4_1/deepseek_v4.1_flash_cann_tech_report.md)。
13. CANN Runtime、GE 项目；Runtime 开源于 2025 年 12 月，GE 项目首发于 2026 年 1 月。[Runtime](https://gitcode.com/cann/runtime)、[GE](https://gitcode.com/cann/ge)。
14. CANN ops-transformer，DSV4 稀疏注意力与索引算子进展，2026 年 6 月。<https://gitcode.com/cann/ops-transformer>
15. CANN 通信库：[HCCL](https://gitcode.com/cann/hccl)、[HCOMM](https://gitcode.com/cann/hcomm)、[HIXL](https://gitcode.com/cann/hixl)。HCCL 项目于 2025-11-30 开源，HCOMM 对称窗口进展标注 2026 年 6 月。
16. 华为，HUAWEI CONNECT 昇腾软件生态更新，2026-09-17；[华为原文](https://www.huawei.com/en/news/2026/9/hc-wang-keynote)、[TorchNPU 仓库](https://github.com/Ascend/pytorch)。
17. vLLM Ascend，v0.30.0 稳定版，2026-10-29。<https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0>
18. 华为昇腾社区，CANN 9.3.0-beta.1 版本公告，2026-11-13。[社区版产品公告](https://www.hiascend.com/productbulletins?tag=community)。
19. CANN TorchTitan-NPU，PR #1456：V4.1 Inductor fullgraph 修复，2026 年 12 月；核查日期：2026-12-04，页面核实已合入 0.3.0 分支。<https://gitcode.com/cann/torchtitan-npu/pull/1456>
20. NVIDIA，CUDA Toolkit 13.5，2026 年 11 月。[发行档案](https://developer.nvidia.com/cuda-toolkit-archive/)、[发布说明](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/)、[NVCC 文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)。
21. NVIDIA，CUTLASS 的 Blackwell SM100 低精度内核与设备专化文档，固定到 2026-09-03 更新版本。[Blackwell 说明](https://github.com/NVIDIA/cutlass/blob/1b5b7d30623ad7021cfce8066fa08801b305b137/media/docs/cpp/blackwell_functionality.md)。
22. NVIDIA，NCCL 设备发起通信（设备端 API 自 v2.28 引入，文档分版本）。<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html>
23. NVIDIA，CUDA GPU Compute Capability，滚动产品表，未标独立发布日期。<https://developer.nvidia.com/cuda/gpus>
24. DeepSeek-AI，DeepInfer 离线 benchmark 与 PPL 回归，`68f0edb`，2026-12-02。[固定版本测试说明](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/examples/README.md)。
{: .references }
