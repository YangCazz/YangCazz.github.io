---
layout: post
title: "DeepSeek 的双后端怎么做出来：昇腾 950DT、CANN 与 CUDA"
date: 2026-12-03 23:00:00 +0800
permalink: /2026/12/03/deepseek-ascend-cann-cuda-ecosystem/
categories: [AI, 软件工程]
tags: [架构设计, 工程实践, 深度学习, LLM]
excerpt: "从 DeepSeek 12 月 1 日的线上数据出发，对照昇腾 950DT 与 SM100，拆开缓存复用、单卡解码和服务调度，再看同一个模型如何走上两套后端。"
image: "/assets/images/research/20261203/deepseek-ascend-ecosystem/dual-backend-atlas-v1.jpg"
cover_image: "/assets/images/covers/ai-dev-tools.jpg"
---

## 12 月 1 日的线上对比，先看这张表

DeepSeek 在 12 月 1 日宣布开源昇腾版 DeepInfer 的生产推理代码，同时公开了一张 V4.1-Flash 的线上运行数据。这次的新闻不是又发了一份模型报告，而是**原来在纸面上讲得通的模型，在昇腾 950DT 的真实业务里跑出了什么结果**。同一张表里，昇腾 P50 首字时延是 277 ms，另一列是 205 ms；昇腾每张解码卡吞吐为 7.409K token/s，对照是 17.84K。两件事可以同时成立：昇腾已经在承接线上流量，在这次披露里单卡指标也确实还有差距。<cite>[27]</cite>

**[查看 DeepSeek 公众号原文](https://mp.weixin.qq.com/s/8Y1J1SYx3F6qTCtIlD3pWg) · [打开《实际线上运行数据》原图（媒体转载）](https://q4.itc.cn/q_70/images03/20261201/7934fc84c0564d35acfe695cde9d8763.png)**

下表是按原图重排的关键数据，不是重新跑分。观测窗口为北京时间 **2026 年 12 月 1 日 16:00–18:00**。表中合并列给出的平均输入长度为 98.44K token，平均输入缓存命中率为 97.20%，KV 不活跃后仍保留超过 72 小时。公告列名是“某竞品”；同版 DeepInfer 部署问答把相同的 17.6／47.5 美元卡时收入分别列在昇腾与 SM100 名下，所以对照可追到 **SM100**，但不能据此确认具体板卡型号、超节点拓扑或逐请求配对。<cite>[6]</cite><cite>[27]</cite>

| 数据口径 | 昇腾 950DT-PC16 UBL128 | 公告中的“某竞品” |
| --- | ---: | ---: |
| Prefill 每卡满载吞吐，不含缓存命中 | 26.03K token/s | 77.74K token/s |
| Prefill 每卡满载吞吐，含缓存命中 | 929.6K token/s | 2.776M token/s |
| 首字时延 P50／P90 | 277／459 ms | 205／380 ms |
| Decode 每卡吞吐 | 7.409K token/s | 17.84K token/s |
| 单流输出速度 | 137.9 token/s | 238.9 token/s |
| Prefill 与 Decode 卡数之比 | 1.24:1 | 1:1 |
| 每卡每小时收入，按闲时价折算 | ¥117.9 | ¥318.1 |

最容易读错的是 929.6K。用不含缓存命中的 26.03K 除以 2.8% 的未命中部分，得到约 929.6K。这是把**已复用的输入**算回服务吞吐，约 36 倍不等于算子快了 36 倍；277 ms 也不能外推成从零计算近 100K token 的首字时延。如果只把命中率降到 90%、假设未命中处理能力不变，同口径吞吐就是约 260K token/s。这只是分母敏感性，不是另一次测量；它解释了为什么复现这份数据，先要复现前缀复用分布和缓存系统，而不是只拿到同型号的卡。<cite>[6]</cite><cite>[27]</cite>

按原表直接比，不含命中的预填吞吐约为对照的 33.5%，解码每卡约 41.5%，单流约 57.7%。三者的分母不同，不能合成一个“昇腾速度”。预填和解码的卡数配比也不同，单卡数字不能直接当作整个集群的单位服务成本。¥117.9 与 ¥318.1 使用闲时计价，预填按 80% 负载折算，**是收入估算，不是利润、每卡成本或能效**。还需要同一请求分布下的成功量，以及硬件、电力、网络、存储和运维成本，才能回答哪条路线更划算。<cite>[6]</cite><cite>[27]</cite>

## 12 月的代码与 9 月的模型报告，分别回答什么

DeepInfer 的编译目标从 NVIDIA 改成昇腾，Python 仍然可以写 `import deep_gemm`；NVIDIA 路径的 FP8 缩放张量却不能原样交给昇腾内核。昇腾实现把 K 方向相邻的两个 UE8M0 缩放因子打包成 `int16`，再按 MN-major 排布。**模型和上层接口能共用，低层数据布局、通信和整套服务不能原样迁移。** 下面读代码就是为了找出这条边界。<cite>[1]</cite><cite>[2]</cite>

9 月 17 日的报告解释 V4.1-Flash 的架构，10 月 17 日的 `-1017` 是权重更新；12 月 1 日的公告与公开提交才是这次生产路径更新，12 月 2 日另有昇腾初始化修正。以下报告旧图仅用于解释模型能力和 KV 压缩设计，不作为 12 月的硬件或服务对比数据。<cite>[3]</cite><cite>[4]</cite><cite>[5]</cite><cite>[27]</cite>

## 架构背景：9 月模型报告能解释什么

<figure class="research-figure" style="width:100%;max-width:540px;margin-inline:auto;">
  <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/dsv41_agentic_performance.png' | relative_url }}" title="查看原尺寸图"><img src="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/dsv41_agentic_performance.png' | relative_url }}" alt="DeepSeek 与同代模型在 Terminal-Bench 3.0、DeepSWE v1.1、CyberGym 和 Automation-Bench 的分数对比。" width="3801" height="2640" style="width:100%;height:auto;" loading="lazy" decoding="async"></a>
  <figcaption>DeepSeek 报告图 1(a)：Agent 基准对比。DeepSeek-AI 原图，未改动。比较的是指定评测设置下的成绩，不是通用 Agent 排名。 <a href="https://arxiv.org/html/2609.19969v1#S0.F1">原出处</a> · <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/LICENSE-model-card-MIT.txt' | relative_url }}">MIT 许可</a></figcaption>
</figure>

这张图真正有用的是横着读。V4.1-Flash 在 DeepSWE v1.1 得到 74.2，报告的 Opus-5 是 74.0；换到 Terminal-Bench 3.0，分别是 30.0 和 43.3。只挑第一项会写成“追平”，只挑第二项又会漏掉真实进步。再纵向看报告表 4：**同一个 V4.1-Flash**，换 mini-SWE 和 Codex 脚手架，DeepSWE v1.1 是 74.2 和 65.6，相差 8.6 个百分点。这个差值不能用来给工具排榜，却足够提醒做 Agent 选型的人：模型权重、工具接口、上下文管理和停止条件都属于验收对象。0.2 个百分点也不能在缺少不确定性分析时当作领先。这里引用的是 9 月原报告，不把成绩自动沿用到 10 月的 `-1017`。<cite>[3]</cite><cite>[4]</cite><cite>[25]</cite>


V4.1-Flash 报告列出 552B 主干参数、另有 196B Engram 参数，最长上下文 100 万 token；单 token 激活量在 prefill 约 8B、decode 约 16B。总参数量关系到权重怎么放，激活参数量关系到每一阶段做多少工作，两者不能互替，也不能直接算出在线服务显存。<cite>[3]</cite>

**CED 把长输入的主工作留在下半层。** 普通逐层 prefill 从每层自己的隐藏状态生成该层 KV。V4.1 的全局注意力不同：上半部分需要新建全局 KV 的层，可从中点隐藏状态出发，用各自投影权重生成，不必为整段输入完整跑一遍上半层。这个变化不适用于所有局部状态：滑窗注意力仍有逐层状态，解码器用有限后缀回放近似补上。因而是长序列下少做大段 prefill，并不是所有输入首字延迟都直接减半。<cite>[3]</cite>

**CSA2 把“缓存内容”和“选哪一段缓存”拆成两件事。** Full 层生成主 KV 和索引；Reindex 层复用主 KV 和索引键，但重新打分挑 Top-K；Reuse 层连选出的下标也沿用。三种层仍然各自产生当前 query 和局部滑窗 KV。解码时，较早的 Full 层为后续重打分层筛出候选池，后者不必每次扫遍全历史。再加上 FP4 主 KV，论文给出的 **890 B/token** 是常驻 HBM 的全局 KV，约为前代 V4-Flash 的四分之一；同长的持久化缓存约为八分之一，另有滑窗近似回放贡献。890 B × 100 万约 **0.89 GB**，只是按论文口径计算的一条序列的全局缓存载荷，不含模型权重、滑窗驻留、工作区、分配器余量、批量与副本。也不是说注意力全过程都以 FP4 计算。<cite>[3]</cite>

<figure class="research-figure" style="width:100%;max-width:500px;margin-inline:auto;">
  <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/dsv41_kv_cache.png' | relative_url }}" title="查看原尺寸图"><img src="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/dsv41_kv_cache.png' | relative_url }}" alt="DeepSeek V1 为 389120 字节，V3.2 为 48068 字节，V4 Flash 为 3514 字节，V4.1 Flash 为 890 字节。" width="3801" height="2640" style="width:100%;height:auto;" loading="lazy" decoding="async"></a>
  <figcaption>DeepSeek 报告图 1(b)：各代模型每 token 的全局 KV。DeepSeek-AI 原图，未改动。单位是 B/token，仅指全局 KV，不是总显存。 <a href="https://arxiv.org/html/2609.19969v1#S0.F1">原出处</a> · <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/LICENSE-model-card-MIT.txt' | relative_url }}">MIT 许可</a></figcaption>
</figure>

另一个指标更容易被误读：[报告原图 2](https://arxiv.org/html/2609.19969v1#S1.F2) 中，4K 到 1M 的单 token 解码计算量约增加 25%，但这是按 BF16／FP8／FP4 分别乘 1／0.5／0.25 的**加权 FLOPs**。它不计缓存搬运、通信等待和批调度，不能读成“100 万上下文只慢 25%”。读实现时，可以把[原图 3 的 20＋20 层结构](https://arxiv.org/html/2609.19969v1#S1.F3)、[原图 4 的三种 CSA2 模式](https://arxiv.org/html/2609.19969v1#S2.F4)及[原图 5 的候选池](https://arxiv.org/html/2609.19969v1#S2.F5)对着看：这几张分别解释哪里算、哪些状态跨层复用、哪些位置还需重新打分。它们不是芯片性能测试。<cite>[3]</cite>

两个设计直接改了负载形状：prefill 要少做重复工作，decode 要在很短的每步里搬缓存、找 Top-K、调度专家并做验证。**移植时真正要对齐的，不只是模型文件，还包括这些张量在哪、按什么布局存、什么时候跨卡。** <cite>[3]</cite><cite>[6]</cite>

## 从 DeepInfer 的构建脚本往下读

<figure class="research-figure" style="width:100%;max-width:600px;margin-inline:auto;">
  <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/dual-backend-atlas-v1.jpg' | relative_url }}" title="查看原尺寸图"><img src="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/dual-backend-atlas-v1.jpg' | relative_url }}" alt="DeepSeek V4.1 Flash 与 DeepInfer 分到两条后端路径：NVIDIA 的 DeepGEMM、DeepEP 与 CUDA/NCCL，以及昇腾的 DeepGEMM-Ascend、DeepEP-Ascend 与 CANN/HCCL。" width="1440" height="960" style="width:100%;height:auto;" loading="lazy" decoding="async"></a>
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

## 用仓库离线曲线定位瓶颈，不替代线上表

**预填原图：每卡处理未命中前缀缓存的 token，对应每个 prefill step 的耗时。** 两边都在各自一个 scale-up 域内扫批量，但 NVIDIA 用 4 张设备、昇腾用 8 张。横轴不是首 token 延迟，也没有覆盖整段冷缓存请求的排队、视觉编码和 KV 传输。以图里的吞吐乘卡数，只能换算该离线配置的聚合速率，不能换算服务容量。<cite>[5]</cite><cite>[24]</cite>

<div class="research-figure-pair" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:1rem;align-items:start;max-width:880px;margin:1.5rem auto;">
<figure class="research-figure" style="width:100%;max-width:540px;margin:0 auto;min-width:0;">
  <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/prefill_pareto.png' | relative_url }}" title="查看原尺寸图"><img src="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/prefill_pareto.png' | relative_url }}" alt="SM100 每卡非缓存输入吞吐与每步延迟曲线。" width="1350" height="930" style="width:100%;height:auto;" loading="lazy" decoding="async"></a>
  <figcaption>DeepInfer 原图：SM100 预填。EP4/DP4，128K 总上下文，图中标注为每个 DP rank 的 prefill 批量。 <a href="https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/images/prefill_pareto.png">原出处</a> · <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/LICENSE-deepinfer-Apache-2.0.txt' | relative_url }}">Apache-2.0 许可</a></figcaption>
</figure>
<figure class="research-figure" style="width:100%;max-width:540px;margin:0 auto;min-width:0;">
  <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/prefill_pareto_ascend.png' | relative_url }}" title="查看原尺寸图"><img src="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/prefill_pareto_ascend.png' | relative_url }}" alt="昇腾 950 每卡非缓存输入吞吐与每步延迟曲线。" width="1350" height="930" style="width:100%;height:auto;" loading="lazy" decoding="async"></a>
  <figcaption>DeepInfer 原图：昇腾 950 预填。EP8/DP8，128K 总上下文；与 SM100 子图轴范围不同。 <a href="https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/images/prefill_pareto_ascend.png">原出处</a> · <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/LICENSE-deepinfer-Apache-2.0.txt' | relative_url }}">Apache-2.0 许可</a></figcaption>
</figure>
</div>

**解码原图：两边都是 64 张设备，仍不是在线对照。** 固定 131,072 上下文、三枚草稿，脚本用实测 steps/s 乘 `1 + nextn × acceptance` 换算单用户速度，再结合并发与 CP 得到每卡吞吐。75% 是传入画图程序的假设，两条轴都受它影响。按同一公式、假设 step 耗时和并发不变，把接受率从 75% 改成 50%，每步折算从 3.25 降到 2.50 token，两个坐标都约低 23%。这是敏感性计算，不是另一次实测。在线端还要按请求类型记录有效输出和实际接受量；如果只截取曲线高点，无法知道慢请求、失败或缓存抖动花了多少资源。<cite>[5]</cite><cite>[24]</cite><cite>[26]</cite>

<div class="research-figure-pair" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:1rem;align-items:start;max-width:880px;margin:1.5rem auto;">
<figure class="research-figure" style="width:100%;max-width:540px;margin:0 auto;min-width:0;">
  <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/decode_pareto.png' | relative_url }}" title="查看原尺寸图"><img src="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/decode_pareto.png' | relative_url }}" alt="SM100 每卡输出吞吐与单用户生成速度的离线估算曲线。" width="1350" height="930" style="width:100%;height:auto;" loading="lazy" decoding="async"></a>
  <figcaption>DeepInfer 原图：SM100 解码。EP64/DP64，128K 上下文，固定三枚草稿、75% 接受率折算。 <a href="https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/images/decode_pareto.png">原出处</a> · <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/LICENSE-deepinfer-Apache-2.0.txt' | relative_url }}">Apache-2.0 许可</a></figcaption>
</figure>
<figure class="research-figure" style="width:100%;max-width:540px;margin:0 auto;min-width:0;">
  <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/decode_pareto_ascend.png' | relative_url }}" title="查看原尺寸图"><img src="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/decode_pareto_ascend.png' | relative_url }}" alt="昇腾 950 每卡输出吞吐与单用户生成速度的离线估算曲线。" width="1350" height="930" style="width:100%;height:auto;" loading="lazy" decoding="async"></a>
  <figcaption>DeepInfer 原图：昇腾 950 解码。EP64/DP64，同为三枚草稿、75% 折算；纵轴比例不同。 <a href="https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/images/decode_pareto_ascend.png">原出处</a> · <a href="{{ '/assets/images/research/20261203/deepseek-ascend-ecosystem/LICENSE-deepinfer-Apache-2.0.txt' | relative_url }}">Apache-2.0 许可</a></figcaption>
</figure>
</div>

华为 9 月报告另有一组 EP32、128K、假设接受率 0.85 的 TPOT 与吞吐数据。它不含服务调度及框架负载均衡，既不是上述 EP64 曲线的第二次复现，也不能拿来补出某个线上跨平台倍率。<cite>[12]</cite>

## 从跑通到可替换，我会怎么验收

| 测试 | 固定什么、记录什么 | 失败意味着什么 |
| --- | --- | --- |
| 同权重对齐 | 固定 `-1017`、分词器、模板、请求和解码设置；先用固定参考序列检查选定位置的 logits、交叉熵和已知的数值与输出约束，再看实际生成的工具调用及结构化输出。记录 4K／128K／近 1M、文本／图像和冷／热两种缓存的差异。 | 仓库的短／长 PPL golden 按平台、负载和 DP rank 存储，测的是各后端对自己生成序列的回归指纹，即使各自通过也不能替代同输入的正确性检查。<cite>[24]</cite> |
| 同延迟约束下的有效吞吐 | 回放同一批到达时间、输入/输出长度和前缀复用关系，逐级加并发。分别记排队、视觉编码、prefill、KV 交接和 decode；报告 p95/p99 TTFT、token 间隔、超时和成功率。以**同时满足质量与延迟门槛**的成功请求计算有效吞吐和每百万有效输出 token 成本。 | 算子峰值高但业务吞吐低，先查阶段配比、KV 热度、草稿接受率和跨域压力，而不是先归因于芯片。<cite>[6]</cite><cite>[24]</cite><cite>[26]</cite> |
| 不换业务的升级，与不换硬件的换模 | 分别更换一个驱动／运行时版本、部署一个新 checkpoint 或另一模型；记录出包到通过验收的耗时、重写的内核、开关回退、能否定位一次人为制造的尾延迟异常。 | 如果同一模型很快，但换模、升级和追根因都要回到硬件团队，就仍然是经过特调的交付路径，不能当作生态可替换。 |

这三层里，本文的代码证据主要覆盖第一层的实现和回归入口。第二层有 12 月两小时的厂商线上披露和独立的**仓库离线曲线**，但没有配对请求、错误率、p99 延迟和成本数据；第三层没有同场数据。我没有在匹配硬件上重跑这些实验，不据此给 CANN 和 CUDA 排统一的代际、性价比或能效名次。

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
25. DeepSeek-AI，V4.1-Flash 官方模型卡随 2026-09-10 发布；图 1 的两个 PNG 与 2026-09-17 的 arXiv v1 文件一致。[模型卡与许可](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md)、[报告图 1](https://arxiv.org/html/2609.19969v1#S0.F1)、[报告表 3](https://arxiv.org/html/2609.19969v1#S5.T3)、[报告表 4](https://arxiv.org/html/2609.19969v1#S5.T4)。
26. DeepSeek-AI，DeepInfer 昇腾与 SM100 离线曲线与脚本，随 2026-12-01 性能更新公开。[曲线原出处](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/README.md#performance-benchmarks)、[折算公式](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/examples/sweep/plot_pareto.py#L58-L75)。
27. DeepSeek，《DeepSeek 开源生产级昇腾推理代码：国产算力换挡提速》，2026-12-01。[公众号原文](https://mp.weixin.qq.com/s/8Y1J1SYx3F6qTCtIlD3pWg)；[公告所载线上对比原图（潮新闻／钱江晚报转载）](https://q4.itc.cn/q_70/images03/20261201/7934fc84c0564d35acfe695cde9d8763.png)；[转载页](https://m.sohu.com/a/1109008414_121627717/)。
{: .references }
