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
excerpt: 同一个模型，为什么网页能上线，权重却不一定能开放？从一台影像工作站说起，再看 RSA-2048 传闻能支持什么判断。
image: "/assets/images/covers/deepseek-systemic-risk-20261204-v2.jpg"
cover_image: "/assets/images/covers/deepseek-systemic-risk-20261204-v2.jpg"
---

## 引言

假设给医院做一个影像工作站：模型一开始只读报告，后来业务方希望它能把结构化结果写回系统。模型没换，但我会要求重新验收。不是因为它突然变聪明了，而是它原来答错了，最多给人看见一段错话；现在如果写错，错误就可能落进另一个病例的记录里。

我读 DeepSeek 12 月公开的《AI 系统性风险管理政策摘要》，最在意的也是这种变化：权重给下游以后，原来负责兜底的人还在不在？文件不是国家条例，也没有说下一代模型不开放。它做了一个更具体的区分：自营服务和可下载权重，不能拿同一份评测结论放行。<cite>[1]</cite>

## 下载权重时，哪些东西下载不到？

既然模型一样，为什么不能共用一次安全评估？网页和 API 是 DeepSeek 自己运行的。出了问题，可以限制账号、关掉功能、换版本。下载到本地的是权重，不包含那套在线服务才有的防护和运营措施。厂商能更新下载页，却不能让别人的旧副本一夜之间停跑。反过来，已经从在线服务流出去的内容也收不回来；托管服务只是多了干预手段，并不是天然安全。<cite>[1]</cite>

按摘要，所有拟开放权重的候选模型，都要在不依赖厂商服务层护栏的条件下，评估网络攻击、化学与生物风险、有害操纵和失控。这里移出评估的是服务层防护，不是抹去训练留在权重里的安全行为。同一个模型若同时考虑两个渠道，先判断自营服务的风险能否接受，再另行判断权重发布。服务能上线，不代表权重可以下载。<cite>[1]</cite>

<figure class="research-figure research-figure--scientific">
  <img src="{{ '/assets/images/research/20261204/deepseek-systemic-risk/release-gates-v2.svg' | relative_url }}" alt="同一个候选模型分别接受自营服务和开放权重评估，前者包含服务层护栏，后者不依赖它。" width="1536" height="1024" style="width:100%;height:auto;" loading="lazy" decoding="async">
  <figcaption><strong>同一模型的两道发布关。</strong> 水平箭头是各渠道的判断顺序。通过服务评估不代表权重获准发布。依据 DeepSeek 摘要 II、VII 节。 <a href="{{ '/assets/images/research/20261204/deepseek-systemic-risk/release-gates-v2.svg' | relative_url }}">打开矢量原图</a>。</figcaption>
</figure>

L1、L2、L3 是**按风险领域**做的比较，依次对应低于最强可比开放权重模型、达到或超过它但低于受控前沿、达到或超过受控前沿。它不是一张总榜，也没有给出一条同行都适用的分数线。L2、L3 和对标不明确的情况都要做红线分析；若可能触及某项红线，就按 L3 处理。L2 及以上的开放权重发布要经委员会批准；L3 还得有证据说明缓解后的风险离红线有足够余量，并把依据存档。<cite>[1]</cite>

按同行评估有用，但不能拿同行做兜底。假如每一家的新版本只比市面上最强的开源模型多一点能力，单次看似不算跃迁；连续几个版本，把成本压低、把操作变简单后，原先只有少数团队能做的事就可能变得普遍。DeepSeek 已把累积影响纳入框架，至少每年评估一次。我会在分发方式变了、关键能力的获取成本显著下降时再补做一次，不等年度复盘。<cite>[1]</cite>

## 谁能检查那份发布决策？

国内《生成式人工智能服务管理暂行办法》关注的是面向境内公众的服务及提供者责任。其中，第 17 条针对具有舆论属性或者社会动员能力的服务规定安全评估和算法备案；直接调用已备案模型的应用或功能，网信办另有地方登记口径。内部研发不落入该办法的公众服务范围，并不免除数据和行业义务。生成合成内容的标识要求又是另一件事。全国网安标委的《人工智能安全治理框架 3.0》属于技术治理文件，也不是 DeepSeek 红线引用的那份研究框架。<cite>[2]</cite><cite>[3]</cite><cite>[4]</cite><cite>[5]</cite><cite>[6]</cite>

2024 年首尔峰会上，OpenAI、Anthropic、Google、智谱等企业作过一项自愿承诺：严重风险压不到可接受的范围，极端情况下就不开发或部署。官方名单没列 DeepSeek。可以用它来比较公司如何设门槛，不能把两份文件当成同一组签署人的决定。<cite>[7]</cite>

真正难办的是，厂商既掌握材料，又决定哪些材料能给别人看。DeepSeek 说会委托独立评测，并在模型卡给出结果摘要和发布理由。下一次发版，我会先看两样东西：**评测对象是不是实际放出去的那个版本，评测没覆盖什么有没有写出来。** 这两样都没有，一句“通过评测”很难支撑下一步判断。<cite>[1]</cite>

不必把有风险的测试细节放上网。模型版本、评估范围、局限和为什么放行应该公开；证据本身可以给没有直接商业利害的评审方，在受控条件下复核。这样做也能防止另一件事：拿安全当理由无限期收紧独立研究和本地部署。托管模式便于停用，并不能替代开放权重带来的独立检查能力；决定限制开放的人，也应说明被限制的能力和已有替代选项。

## RSA-2048 的消息，究竟说了什么？

这几天容易把三条消息读成一条。11 月 30 日，Anthropic 公布的是**格密码的理论研究**，不是 RSA 大整数分解。CIRG 和英国 NCSC 的评估是：即便理论上对某些参数增长情形有改进，用到现行 ML-KEM、ML-DSA 的参数上，新方法所需资源仍远超实际可用范围。结果值得跟，但不是部署中的算法已被攻破。<cite>[8]</cite><cite>[9]</cite>

<figure class="research-figure research-figure--scientific">
  <a href="https://x.com/AnthropicAI/status/2127538548119339339"><img src="{{ '/assets/images/research/20261204/deepseek-systemic-risk/x-anthropic-lattice.jpg' | relative_url }}" alt="Anthropic 在 X 发文介绍格密码研究，原帖开头截图节选" loading="lazy" decoding="async"></a>
  <figcaption><strong>Anthropic 原帖节选</strong>（2026-11-30，X 官方嵌入页截图）。截图说明研究对象，技术结论以评审材料为准。<a href="https://x.com/AnthropicAI/status/2127538548119339339">查看原帖</a>。</figcaption>
</figure>

12 月 2 日，美国 ONCD、NSA 和 CISA 表示收到过涉及部分在用密码系统的披露，公开评估未见即时、广泛的威胁。声明没有逐项公布受影响的算法，也没把这些披露与 Anthropic 公布的论文一一对应。同日，OpenAI、Anthropic、Google 等八家公司支持加快迁移到 NIST 的后量子密码标准。**两份声明加起来，也不是 RSA-2048 已被实际破解的证据。** 这是公开证据的边界，不是对未公开结果的断言。<cite>[10]</cite><cite>[11]</cite>

<figure class="research-figure research-figure--scientific">
  <a href="https://x.com/OpenAI/status/2128337212819357795"><img src="{{ '/assets/images/research/20261204/deepseek-systemic-risk/x-openai-pqc.jpg' | relative_url }}" alt="OpenAI 在 X 转发八家公司后量子密码联合声明，原帖开头截图节选" loading="lazy" decoding="async"></a>
  <figcaption><strong>OpenAI 原帖节选</strong>（2026-12-02，X 官方嵌入页截图）。这是迁移倡议，不是对 RSA-2048 的破译公告。<a href="https://x.com/OpenAI/status/2128337212819357795">查看原帖</a>。</figcaption>
</figure>

<figure class="research-figure research-figure--scientific">
  <img src="{{ '/assets/images/research/20261204/deepseek-systemic-risk/rsa-evidence-v2.svg' | relative_url }}" alt="三类公开材料各自回答不同的问题：格密码理论结果、政府对披露的评估、企业迁移倡议；都没有证明 RSA-2048 被实破。" width="1536" height="1024" style="width:100%;height:auto;" loading="lazy" decoding="async">
  <figcaption><strong>三类公开证据。</strong> 颜色区分研究、机构评估和行业倡议，编号是阅读顺序，不表示后一份文件由前一份研究引起。 <a href="{{ '/assets/images/research/20261204/deepseek-systemic-risk/rsa-evidence-v2.svg' | relative_url }}">打开矢量原图</a>。</figcaption>
</figure>

工程上没必要对着传闻仓促换钥，但“等有人证明实破再开始准备”也不可靠。举个例子：一套设备用 RSA 证书做身份认证，不代表它也用 RSA 建立会话密钥。TLS 1.3 已去掉静态 RSA 密钥交换，还能使用 RSA 签名做认证。NIST 的 ML-KEM 用于密钥封装，ML-DSA 和 SLH-DSA 用于签名，不能把它们当成能互换的配置项。<cite>[12]</cite><cite>[13]</cite>

如果我负责这类系统，会先查两处：需要长年保密的数据走什么传输链路，服役多年的离线设备又怎样验证软件更新。前者关心密文今天被留存，未来是否还能保密；后者关心旧设备多年后能不能验证新版、撤下旧密钥。盘点时把算法、库和版本、证书链、供应商能不能升级分开记，先在隔离环境做兼容验证。算法的数学安全性、某个实现的缺陷，以及某把私钥泄露，要求的处置不同。<cite>[14]</cite>

## 下一版，比这份摘要更重要

我的预期不是 DeepSeek 从此关上开放权重这扇门，而是同代模型在不同渠道上，越来越可能有不同的上线时间、工具权限和能力范围。要判断这是不是治理措施，还是只给商业差异化找理由，就看接下来几代模型的卡片能不能解释：哪个风险促成了差异、采用了什么措施、什么证据会让决定改变。如果同代前沿能力长期同步开放，又有独立评估支撑，那我会修正这个预期。

密码这边，我更担心供应商不再维护、证书链换不了、老设备不能升级，最后拖延的不是选算法，而是整个迁移。这个判断也有前提：如果出现经独立验证、对现用参数且资源实际可及的突破，应急顺序就要改，不能按原迁移计划慢走。

回到开头那台影像工作站。产品要开放写回，我会先拿合成病例检验四件事：它是否默认只读，写回是否另有批准，切换病例之后迟到结果能不能被拒绝，停用之后还能不能产生写入。这四件事过了，比再看一遍模型的通用榜单有用。DeepSeek 下一次要不要公布权重，也应该有这样一组具体、能被质疑的验收依据。

*封面为 AI 生成的概念插图，非 DeepSeek 官方图。正文技术图由本文重绘；两张 X 截图为原帖节选，未重绘。*

## 参考文献

1. DeepSeek：《DeepSeek AI 系统性风险管理政策摘要》，2026 年 12 月；参见 II.1–4、VI、VII 节。<https://fe-static.deepseek.com/chat/transparency/a683d4a380e91fbd5582f08ac33b1afc314e51b3d335c5bdf1827cf536498e18.pdf>
2. 国家网信办等七部门：《生成式人工智能服务管理暂行办法》，2023-07-13，第 2、17 条。<https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm>
3. 国家网信办：《关于发布生成式人工智能服务已备案信息的公告（2026 年 9 月至 10 月）》，2026-11-20。<https://www.cac.gov.cn/2026-11/20/c_1796918603542950.htm>
4. 国家网信办等四部门：《人工智能生成合成内容标识办法》发布说明，2025-03-14。<https://www.cac.gov.cn/2025-03/14/c_1743654685899683.htm>
5. 全国网安标委：《人工智能安全治理框架 3.0》发布说明，2026-09-14。<https://www.cac.gov.cn/2026-09/14/c_1791137092283345.htm>
6. 安远 AI、上海人工智能实验室：《前沿人工智能风险管理框架 2.0》，2026-07-19。<https://concordia-ai.com/zh-hans/research/frontier-ai-risk-management-framework-2-0/>
7. 英国政府：*Frontier AI Safety Commitments, AI Seoul Summit 2024*，2024-05-21；所引名单更新于 2025-02-07。<https://www.gov.uk/government/publications/frontier-ai-safety-commitments-ai-seoul-summit-2024/frontier-ai-safety-commitments-ai-seoul-summit-2024>
8. CIRG：*Initial Assessment of Anthropic’s Findings on Lattice Cryptography*，2026-11-30。<https://cirg.org/statements/1/>
9. 英国 NCSC：*Statement on recent post-quantum cryptography research*，2026-12-01。<https://www.ncsc.gov.uk/sites/default/files/2026-12/NCSC-statement-on-recent-post-quantum-cryptography-research_0.pdf>
10. ONCD、NSA、CISA：密码与网络安全能力近期进展联合声明，2026-12-02。<https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/article/4662453/joint-statement-from-oncd-nsa-and-cisa-on-recent-advances-in-cryptographic-and/>
11. Amazon 等八家企业：*Joint statement on transition to post-quantum cryptography*，2026-12-02。<https://openai.com/index/joint-statement-post-quantum-cryptography/>
12. IETF：TLS 1.3，RFC 9846，2026 年 7 月。<https://www.rfc-editor.org/rfc/rfc9846.html>
13. NIST：后量子密码标准 FIPS 203、204、205 发布说明，2024-08-13。<https://www.nist.gov/news-events/news/2024/08/announcing-approval-three-federal-information-processing-standards-fips>
14. NIST：密码敏捷性白皮书，CSWP 39 upd1，2025-12-19 发布，所引版更新于 2026-06-29。<https://csrc.nist.gov/pubs/cswp/39/upd1/considerations-for-achieving-crypto-agility/final>
15. Anthropic：格密码研究发布说明（X 原帖），2026-11-30。<https://x.com/AnthropicAI/status/2127538548119339339>
16. OpenAI：八家公司后量子密码联合声明（X 原帖），2026-12-02。<https://x.com/OpenAI/status/2128337212819357795>
{: .references }
