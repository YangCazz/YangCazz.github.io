---
layout: post
title: "DeepSeek 的开放权重门槛：谁来证明风险可接受？"
date: 2026-12-04 11:00:00 +0800
permalink: /2026/12/04/deepseek-systemic-risk-rsa-pqc/
categories:
- AI
- 软件工程
tags:
- 安全
- AI Agent
- LLM
- Harness Engineering
excerpt: 区分 DeepSeek 的开放权重发布门槛、国内监管与企业联合声明，厘清 RSA-2048 传闻，并提出关于独立复核、系统验收与密码迁移的判断。
image: "/assets/images/covers/deepseek-systemic-risk-20261204.jpg"
cover_image: "/assets/images/covers/deepseek-systemic-risk-20261204.jpg"
---

## 引言

我支持 DeepSeek 把网页/API 与开放权重分开评估，但不认为公司写出一条红线，就已经证明自己能守住它。**发布权重以后，厂商不能统一收回已下载的副本。决定因此不仅影响它自己的用户，还影响没参与这场决策的人。** 谁能核验风险？谁能提出异议？如果证据不足，谁有权叫停？这些问题比“DeepSeek 以后还开不开源”更值得关注。

本文讨论的是 DeepSeek 透明度中心公开、封面署期 2026 年 12 月的《DeepSeek AI 系统性风险管理政策摘要》<cite>[1]</cite>。它不是国家条例，也不是某个模型的安全认证。同期的密码新闻也须另算：八家厂商呼吁加快后量子迁移<cite>[2]</cite>，但这不构成 RSA-2048 已被实际破解的证据。两件事没有已证实的因果联系；把它们放在一起，是因为它们对同一个决策问题给出了方向不同的答案：**难以收回的新能力，要在发布前举证；难以替换的旧基础设施，要在有足够证据判定失守之前做好准备。**

本文按四部分展开：

- **[发布机制](#ds-release)**：区分网页/API 和开放权重的评估边界。
- **[治理边界](#ds-governance)**：对照国内规章、技术框架与行业承诺。
- **[密码证据](#ds-rsa)**：拆开公开理论结果、机构评估与迁移倡议。
- **[未来判断](#ds-outlook)**：提出能被后续证据推翻的判断。

<div id="ds-release" style="scroll-margin-top: 6rem;"></div>

## 政策改变了什么：发布对象不再只是模型

DeepSeek 的摘要针对网络攻击、化学与生物风险、有害操纵和失控四类系统性风险。评测既问模型能做什么，也问它倾向于做什么，以及措施实施后还剩多少风险。工具权限、运行环境、接触到模型的用户，都可能改变答案。它不是产品质量、个人信息、版权或行业安全的总清单。

政策的关键是同一模型、两个评估对象。**网页/API** 由 DeepSeek 运行，厂商可以在模型之外监测和限制访问，也能调整或停用服务；**开放权重**则可能被下游独立运行，厂商服务层的护栏不会随权重交付。因此，拟开放权重的候选模型，在全部四类风险上都要按不依赖服务层护栏的形态评估。这不等于从权重中移除训练形成的安全行为。对双渠道候选，先作服务渠道的接受度判断，再作权重渠道的判断；前者不是后者的许可证。见政策摘要 II.1、II.4 节<cite>[1]</cite>。

<figure class="research-figure research-figure--scientific">
  <img src="{{ '/assets/images/research/20261204/deepseek-systemic-risk/release-gates.svg' | relative_url }}" alt="结构图：服务先独立判断，开放权重另设发布关口" loading="lazy" decoding="async">
  <figcaption>图 1｜按政策摘要 II.1–4、VII 节重绘。一个渠道通过不意味另一个通过。</figcaption>
</figure>

| 档位 | 按风险领域对照 | 发布判断 |
|:---|:---|:---|
| L1 | 低于最强的可比开放权重参考模型 | 在通用评测和接受度要求下，可以提供服务或开放权重 |
| L2 | 达到或超过开放权重参考上沿，但低于前沿参考集 | 发布前做红线分析；满足缓解与批准等条件。开放权重须完成其渠道评估并考虑分阶段发布 |
| L3 | 达到或超过该领域的前沿参考集 | 先做红线分析；开放权重须证明残余风险与红线之间有充分安全裕度，并留存证据。服务也不是自动放行 |

对标结果不明确也要分析红线；如果分析显示可能达到红线场景，就按 L3 处理。L2 及以上的开放权重须经公司人工智能科技伦理委员会批准。这里的分级不是模型总榜排名，更不是某一条榜单分数。DeepSeek 声明会委托独立第三方评估，并在模型卡披露评测结果摘要与发布理由；**公开摘要能证实的是它承诺怎么做，不能据此核验某个模型的等级、评估结论或下一次是否开放权重。** 政策摘要 II.2、VI、VII 节<cite>[1]</cite>

<div id="ds-governance" style="scroll-margin-top: 6rem;"></div>

## 国家办法管责任，企业框架管决策

把所有文件归到“AI 安全监管”名下，会把强制义务、研究参考、企业自律和产业协作混成一件事。

| 原始文件 | 性质 | 它解决的问题 |
|:---|:---|:---|
| 《生成式人工智能服务管理暂行办法》<cite>[3]</cite> | 国内部门规章，2023 年 8 月 15 日施行 | 面向境内公众提供生成式 AI 服务时，提供者承担什么义务。第 17 条对具有舆论属性或社会动员能力的服务规定安全评估与算法备案 |
| 《人工智能生成合成内容标识办法》<cite>[4]</cite>及配套强制性国家标准 | 标识管理规范及技术要求，2025 年 9 月 1 日同步实施 | 如何识别生成合成内容，不回答模型能否开放权重 |
| 全国网安标委《人工智能安全治理框架 3.0》<cite>[5]</cite> | 2026 年 9 月发布的技术治理框架 | 帮助识别和治理风险；不同于 DeepSeek 红线分析参考的安远 AI 与上海人工智能实验室研究框架 2.0<cite>[6]</cite> |
| 首尔峰会前沿 AI 安全承诺<cite>[7]</cite> | 2024 年英韩峰会促成的企业自愿承诺 | 为严重风险设阈值；极端情况下风险不能充分缓解，就不开发或部署。官方名单列有 OpenAI、Anthropic、Google、智谱等，未列 DeepSeek |
| 八家公司后量子密码联合声明<cite>[2]</cite> | 2026 年 12 月 2 日产业联合倡议 | Amazon、Anthropic、Apple、Cloudflare、Google、Microsoft、OpenAI 和 Oracle 支持加快按 NIST 标准迁移，不宣布任何密码算法被破解 |

对开发者而言，两个边界特别实际：其一，未面向境内公众提供的内部研发和应用不落入《暂行办法》的适用范围，但并不因此免于数据保护、个人信息和行业义务。其二，接入已备案 API 不等于自己的应用免于责任；2026 年 11 月网信办公告<cite>[8]</cite>明确区分模型服务备案和直接调用已备案模型的应用或功能登记。对 DeepSeek 而言，通过内部发布评审也不替代外部合规。

**我的判断：企业自评与公共监督要各做一件不同的事。** 企业最了解模型和运行环境，应当对具体发布签字；外部不能只看一张厂商自制的“安全合格证”，应能验证依据，并有不受厂商单方面控制的异议渠道。合理的安排是对公众披露结论、范围、局限和改判条件；对具备资质且利益独立的评审者，受控提供足以复核的证据。既不要求把危险细节向公众公开，也不让“信息敏感”变成所有争议都不可核验的理由。

<div id="ds-rsa" style="scroll-margin-top: 6rem;"></div>

## RSA-2048：争议不在要不要迁移，而在证据能支持什么行动

<figure class="research-figure research-figure--scientific">
  <img src="{{ '/assets/images/research/20261204/deepseek-systemic-risk/rsa-evidence.svg' | relative_url }}" alt="证据时间线：理论成果、政府评估、迁移倡议不等于 RSA 已破" loading="lazy" decoding="async">
  <figcaption>图 2｜日期按原文标注。机构对未详披露事项的评估不等于对 Anthropic 论文的逐项结论。</figcaption>
</figure>

**11 月 30 日，研究和独立初评。** CIRG 的初评<cite>[9]</cite>讨论的是 Anthropic 在结构格问题上的理论进展，不是 RSA 大整数分解。在当前 ML-KEM、ML-DSA 的标准参数下，评审组判断，新方法仍比此前已知方法需要多得多的计算资源。英国 NCSC 12 月 1 日的评估<cite>[10]</cite>未认为它对标准化、已部署的这两种算法构成实际威胁，并维持迁移建议。渐近结果问的是参数按特定方式增长时复杂度如何变化，不直接回答今天部署的参数是否失守。

<figure class="research-figure research-figure--scientific">
  <a href="https://x.com/AnthropicAI/status/2127538548119339339"><img src="{{ '/assets/images/research/20261204/deepseek-systemic-risk/x-anthropic-lattice.jpg' | relative_url }}" alt="Anthropic 在 X 发文介绍格密码研究，原帖开头截图节选" loading="lazy" decoding="async"></a>
  <figcaption><strong>Anthropic 原帖节选</strong>（2026-11-30，X 官方嵌入页截图）。截图说明研究对象，技术结论以评审材料为准。<a href="https://x.com/AnthropicAI/status/2127538548119339339">查看原帖</a>。</figcaption>
</figure>

**12 月 2 日，政府声明与厂商倡议。** ONCD、NSA 和 CISA 联合声明<cite>[11]</cite>称获得了影响部分在用密码系统安全的披露，同时评估近期进展不会造成即时、广泛的威胁。声明没有列出具体受影响的算法，也没有把那些披露逐项等同于 Anthropic 的公开论文；八家公司同日表达的是加速迁移的立场。**截至发稿，所核对的公开原始材料没有证实在实用资源条件下破解规范实现的 RSA-2048。** 这不是对未公开结果的断言，也不是对所有 RSA 实现、密钥管理或配置的担保。

<figure class="research-figure research-figure--scientific">
  <a href="https://x.com/OpenAI/status/2128337212819357795"><img src="{{ '/assets/images/research/20261204/deepseek-systemic-risk/x-openai-pqc.jpg' | relative_url }}" alt="OpenAI 在 X 转发八家公司后量子密码联合声明，原帖开头截图节选" loading="lazy" decoding="async"></a>
  <figcaption><strong>OpenAI 原帖节选</strong>（2026-12-02，X 官方嵌入页截图）。这是迁移倡议，不是对 RSA-2048 的破译公告。<a href="https://x.com/OpenAI/status/2128337212819357795">查看原帖</a>。</figcaption>
</figure>

工程决策要区分三层：**算法受到实用攻击**，影响的是一类系统；**某个实现或配置有缺陷**，先定位受影响的版本和部署；**某把私钥泄露**，先按事件响应处理吊销、换钥和影响范围。三者不需要同一份证据，也不应得到同一份迁移指令。看见 RSA 证书，也不等于连接用 RSA 做密钥交换：TLS 1.3<cite>[12]</cite>已移除静态 RSA 密钥交换，仍可用 RSA 签名做认证。NIST FIPS 203、204、205<cite>[13]</cite>分别规范密钥封装或数字签名，不能当成“一键替换 RSA”的同一种组件。

**我的判断：不应因这波传闻仓促停用 RSA，也不应拿“尚未公开实破”推迟准备。** 假设一套医院数据系统要求部分信息再保密十年，供应商改造和验证要三年。今天可能被留存的密文，风险窗口不能只按下一次设备换代算；而一个离线设备的签名验真，要考虑的是旧设备多年后还能不能安全接收更新，不是把通信加密方案照搬过去。先把数据寿命、设备寿命、升级路径和密码用途列清楚，再按业务场景做迁移测试。NIST 密码敏捷性指南<cite>[14]</cite>提供通用工程参考，不代替具体地区和行业的合规核对。

<div id="ds-outlook" style="scroll-margin-top: 6rem;"></div>

## 现状与未来：我会用什么证据修正判断

我最担心的并不是“所有模型突然变成闭源”，而是**渐渐只有少数厂商既能决定哪些能力开放，又能解释为什么开放或不开放。** 闭源服务能执行限权、监测和停用，却不保证所有危害可撤回：服务一旦输出敏感结果，或未发布权重遭未经授权披露，控制会减弱。过度依赖托管服务也会让独立验证和数据本地治理更难。反过来，全面开放也不等于公共利益最大：一旦无法收回，新增的可获得能力会由未参与决策的人分担后果。我更支持分层发布、可复核的判断依据，以及为本地部署和独立研究保留真实可用的选项。门槛既要挡住严重风险，也不能变成保护市场地位的借口。

还要给“跟同行比较”设一道反证。假设每个版本只让一种能力更便宜一点，单次看起来都没有远超同行；几轮之后，成本和使用门槛可能已经跨过了组织真正能承受的范围。这是相对门槛的局限，并不等于 DeepSeek 忽略了它：摘要明确说会估计边际贡献，并至少每年看一次累积贡献。**我不同意只在表格里看到一行“已评估”就放心。** 对会显著扩大工具权限、改变分发方式或降低能力获取成本的版本，应加做一次针对组合效果的复评，并说明什么信号会暂停发布。政策摘要 II.3、V 节<cite>[1]</cite>

下面是从发稿算起 **12–24 个月的观察假设，不是厂商路线图**：

| 我的判断 | 值得观察的证据 | 什么会让我改判 |
|:---|:---|:---|
| 前沿发布会更多按能力和渠道拆开，但开放权重不会消失 | 同公司同代模型的 API、开放版本、发布间隔与版本级安全说明 | 可比的最强能力长期继续同步开放，且独立评估支持其风险控制；或开放版本持续退化到不可用，显示实际走向全面集中 |
| 组织的安全验收会更多针对完整系统，而非只看模型 | 模型未变，但新增写权限、跨系统接口或持久记忆时，是否要求重新审批 | 多个独立评测发现控制部署条件之后，这些变化并未显著改写风险或故障后果 |
| 密码迁移最大的工程约束会是存量系统和供应商，而不是挑选算法 | 设备可更新性、密钥管理与证书链、跨供应商兼容、老系统退役进度 | 若出现可重复、针对实际参数且资源可及的算法级突破，算法紧急处置将立刻压过正常迁移节奏 |

把这些判断落到一个可执行动作：**下次评审影像站里的 AI 助手，不要只问用哪个模型。** 列清它能读哪个病例、能否写结果、谁批准最终动作、会不会跨出授权病例范围、断开权限后是否还可能继续写入。用合成病例和无效授权验证：默认只读；写回需要独立批准；切换病例后不接收陈旧结果；停用后不再产生新写入，并可追溯已执行动作。这不是在替某个医疗产品下结论，而是在定义比“模型测试通过”更有意义的验收。

## 结语

我最终会用两个问题判断一套治理方案有没有用：**新能力一旦开放，谁还能阻止它扩大影响？旧依赖一旦需要更换，谁能在不打断服务的情况下把它换掉？** 如果答不出，报告写得再完整，也没有把控制权交到真正需要它的人手里。



*封面为 AI 生成概念插图，非 DeepSeek 官方素材。正文两张 X 截图为官方嵌入页节选，未重绘。*

## 参考文献

1. 《DeepSeek AI 系统性风险管理政策摘要》。原始发布或机构评估，核查日期：2026-12-04。<https://fe-static.deepseek.com/chat/transparency/a683d4a380e91fbd5582f08ac33b1afc314e51b3d335c5bdf1827cf536498e18.pdf>
2. 八家厂商呼吁加快后量子迁移。原始发布或机构评估，核查日期：2026-12-04。<https://openai.com/index/joint-statement-post-quantum-cryptography/>
3. 《生成式人工智能服务管理暂行办法》。原始发布或机构评估，核查日期：2026-12-04。<https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm>
4. 《人工智能生成合成内容标识办法》。原始发布或机构评估，核查日期：2026-12-04。<https://www.cac.gov.cn/2025-03/14/c_1743654685899683.htm>
5. 全国网安标委《人工智能安全治理框架 3.0》。原始发布或机构评估，核查日期：2026-12-04。<https://www.cac.gov.cn/2026-09/14/c_1791137092283345.htm>
6. 安远 AI 与上海人工智能实验室研究框架 2.0。原始发布或机构评估，核查日期：2026-12-04。<https://concordia-ai.com/zh-hans/research/frontier-ai-risk-management-framework-2-0/>
7. 首尔峰会前沿 AI 安全承诺。原始发布或机构评估，核查日期：2026-12-04。<https://www.gov.uk/government/publications/frontier-ai-safety-commitments-ai-seoul-summit-2024/frontier-ai-safety-commitments-ai-seoul-summit-2024>
8. 2026 年 11 月网信办公告。原始发布或机构评估，核查日期：2026-12-04。<https://www.cac.gov.cn/2026-11/20/c_1796918603542950.htm>
9. CIRG 的初评。原始发布或机构评估，核查日期：2026-12-04。<https://cirg.org/statements/1/>
10. 英国 NCSC 12 月 1 日的评估。原始发布或机构评估，核查日期：2026-12-04。<https://www.ncsc.gov.uk/sites/default/files/2026-12/NCSC-statement-on-recent-post-quantum-cryptography-research_0.pdf>
11. ONCD、NSA 和 CISA 联合声明。原始发布或机构评估，核查日期：2026-12-04。<https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/article/4662453/joint-statement-from-oncd-nsa-and-cisa-on-recent-advances-in-cryptographic-and/>
12. TLS 1.3。原始发布或机构评估，核查日期：2026-12-04。<https://www.rfc-editor.org/rfc/rfc9846.html>
13. NIST FIPS 203、204、205。原始发布或机构评估，核查日期：2026-12-04。<https://www.nist.gov/news-events/news/2024/08/announcing-approval-three-federal-information-processing-standards-fips>
14. NIST 密码敏捷性指南。原始发布或机构评估，核查日期：2026-12-04。<https://csrc.nist.gov/pubs/cswp/39/upd1/considerations-for-achieving-crypto-agility/final>
15. Anthropic 在 X 发布格密码研究说明，2026-11-30。<https://x.com/AnthropicAI/status/2127538548119339339>
16. OpenAI 在 X 发布八家公司联合声明，2026-12-02。<https://x.com/OpenAI/status/2128337212819357795>
{: .references }
