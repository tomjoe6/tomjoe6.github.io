# 我们为什么要研究 Code2Video

2026-12-06 · 机器学习 · 视频生成 · Code2Video

写完这篇 blog 的时候，GPT 发了 6.3 Astra，打开微信推的是中文区三大顶刊的眩晕瘫坐。Astra 已经能够用 Blender 精细渲染出流浪地球行星发动机、星球大战舰队等规模极大的场景，且兼顾到每个细节的精确运动。但是细看长视频特别是非刚体的材质结构，还是有很浓重的渲染味；而那些较为精细的短视频，则一股Image味（当然不排除可能下一代基模就完善了）。按目前表现来看，Code2Video 这一范式无疑是最能发挥 LLM 和 Diffusion 优点的。

---

之前的blog中提到过[视频生成的推理能力是不是应该交给 LLM 来做](video-world-models-llm.html)，而[前沿视频模型在受控物理评测里的真实得分](world-models-physics.html)也并非理想（Seedance 2.5 综合 57.76/100，自由落体在 100% 画面连贯的前提下物理得分仅 26.61）。

而 Code2Video，或者说 Proxy2Video，就是让 LLM 编写可执行代码生成结构化 Proxy，再交给 Diffusion 做写实渲染，给出的是一种 Factorized Generation 的思路。

## Flow Matching 到底在学什么

现代视频生成基座（Movie Gen、Wan、HunyuanVideo、Seedance 等）大多采用潜空间 Flow Matching（或等价的速度预测扩散目标）。给定经 3D VAE 编码后的干净视频潜变量 $z_1 = E(x) \in \mathbb{R}^{T'\times H'\times W'\times C}$ 与标准高斯噪声 $z_0 \sim \mathcal{N}(0, I)$，构造线性插值路径 $z_t = (1 - t) z_0 + t z_1$，网络 $v_\theta$ 最小化速度场的均方误差：

$$
\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{t,\, z_0,\, z_1}\!\left[\left\| v_\theta(z_t, t, c) - (z_1 - z_0) \right\|_2^2\right].
$$

从公式本身能看出一个结构性偏差：$\mathcal{L}_{\mathrm{FM}}$ 对时空网格里的每一个潜变量分量施加**均等权重的 $L_2$ 惩罚**。令残差 $e_k = v_\theta(z_t, t, c)_k - (z_1 - z_0)_k$ 表示第 $k$ 个时间切片的速度误差，将其按时间均值 $\bar{e} = \frac{1}{T'}\sum_{k=1}^{T'} e_k$ 与帧间变化严格正交分解：

$$
\sum_{k=1}^{T'}\|e_k\|_2^2 = \underbrace{T'\|\bar{e}\|_2^2}_{\text{静态背景与全局外观}} + \underbrace{\sum_{k=1}^{T'}\|e_k - \bar{e}\|_2^2}_{\text{帧间动态变化}}.
$$

在真实视频张量中，绝大多数方差集中在静态背景、表面纹理和光影细节上；而一个严重的物理错误——比如两块刚体穿模 2 厘米、自由落体的加速度慢了一倍——只在极少数局部切片上改变 $e_k - \bar{e}$，在整段视频的总 $L_2$ 能量里占比极低。更进一步，MSE 目标下的贝叶斯最优速度场是条件期望 $v^*(z_t, t, c) = \mathbb{E}[z_1 - z_0 \mid z_t, c]$；当文本条件 $c$ 缺少质量、摩擦或精确 3D 深度时，模型会对多种可能的物理后继取平均，而高频纹理却被首帧与邻帧牢牢锚定。


- **[VideoJAM](https://arxiv.org/abs/2502.02492)**（Chefer et al., 2025）直接指出，标准像素/潜空间重建目标会系统性地偏向外观保真度而牺牲运动动力学；他们不得不在训练期引入联合外观-运动表征预测目标，并在推理期加入 Inner-Guidance 显式把采样轨迹拉向运动一致性。
- **[How Far is Video Generation from World Model](https://arxiv.org/abs/2411.02385)**（Kang et al., 2024）在受控 2D 经典力学测试床上发现，视频扩散模型在分布内（ID）和组合泛化上表现良好，但一旦进入**分布外（OOD）物理外推就彻底失效**。模型并非抽象出了动量守恒或重力方程，而是做基于样本记忆的 **case-based 匹配**，其检索优先级竟然严格服从：

$$
\text{Color} > \text{Size} > \text{Velocity} > \text{Shape}.
$$

- **宏观评测印证**：[VideoPhy-2](https://arxiv.org/abs/2503.06800) 困难子集上语义与物理的联合通过率最高只有 22%；[World Models' Last Exam in Physics](world-models-physics.html) 里所有模型的自由落体视频都 100% 通过了时序连贯性检查，但物理测量均分只有 26.61。画面连贯与物理正确，在当前目标函数下是两件弱耦合的。

## 为什么难以监督 VAE 潜空间

既然 $\mathcal{L}_{\mathrm{FM}}$ 对物理不敏感，为什么我们不在潜空间 $z$ 上直接加物理约束或监督 loss ？

问题在于，现有视频扩散依赖的 3D VAE 是为了像素重建（MSE + LPIPS + KL）训练的，而非为了物理可编辑性或语义解耦。把视频经 3D VAE 压到时空潜网格后，会出现让精细监督几乎失效的性质：

1. **Non-Equivariance**：对像素空间施加一个微小的局部平移或形变 $T_\delta$，其在潜空间里的对应映射并不是干净的局部平移：

$$
E\bigl(T_\delta(x)\bigr) \neq \tilde{T}_\delta\bigl(E(x)\bigr).
$$

   **Alias-Free LDM**（Zhou et al., 2025）表明，标准 VAE 解码器与自注意力模块在亚像素/分数像素位移下会严重破坏移位等变性并引发混叠放大；**EQ-VAE**（Kouzelis et al., 2025）同样指出标准 VAE 对缩放、旋转等语义不变变换缺乏等变性，单靠在潜空间补上等变正则就能让 DiT-XL/2 收敛提速 $7\times$。

2. **重建与生成的优化悖论**：**VA-VAE**（Yao & Wang, 2025）和 **REPA**（Yu et al., 2024）揭示，为了压低像素重建误差而提高潜变量维度，反而会让潜空间结构变得晦涩、高度纠缠，拖慢下游扩散模型的学习；**SSVAE**（Liu et al., 2025）进一步指出，视频 VAE 潜空间的时空频谱分布与通道特征谱高度耦合，微小局部像素改动往往在多个通道和相邻时间块上引发非局部联动。

3. **不可程序化审计**：无法在一段 $z \in \mathbb{R}^{T'\times H'\times W'\times C}$ 上写出精确的函数去检查“A 积木有没有穿进 B 积木 0.05 米”或“橙绳是否完整绕柱 360°”。即使把 $z$ 解码成 2D 视频再交给 VLM 当裁判，**VideoRSI**（Chen et al., 2026）实验也证明大量 4D 几何错误（深度穿模、背面遮挡、相机漏拍）会穿透 2D VLM 裁判的视线。

![端到端潜空间 Flow Matching 与因子化 Code2Video 的监督闭环对比](assets/blog/why-code2video/fig1-fm-vs-code2video.png)

## 预训练卷出物理有多贵

既然损失函数和潜空间都有天然偏置，工业界的解法很直接：用数据和算力硬填分布覆盖面，叠加大规模人工偏好 DPO / RLHF。但翻看一些公开的技术报告，就能看清这条路的准入门槛：

| 模型 / 工序 | 核心规模 | 披露 / 测算的算力与数据量级 | 备注 |
| :--- | :--- | :--- | :--- |
| **NVIDIA Cosmos**（2025） | Physical AI 世界基座 | **10,000 张 H100 × 3 个月**（约 **2,160 万 H100 GPU·h**） | 2,000 万小时原片 / 9,000 万亿 token，云算力折算约 **\$40M–\$65M**；仅 Hopper 清洗就需 40 天 |
| **OpenAI Sora**（2024，行业测算） | 旗舰闭源视频 DiT | **4,200–10,500 张 H100 × 1 个月**（约 **300 万–750 万 H100 GPU·h**） | Factorial Funds 测算，单次 Final Run 达 **\$6M–\$20M+** 量级，不含前期迭代 |
| **Meta Movie Gen**（2024） | 30B Transformer | 最高 **6,144 张 H100** 并行（Epoch AI 估算约 $1.6 \times 10^{24}$ FLOP） | 73K 视频 token 上下文，含音视频联合训练 |
| **HunyuanVideo 1.5**（Tencent, 2025） | 大规模开源 DiT 数据漏斗 | **1,000 万小时**原片 → **8 亿 clip** | 仅前置 VLM 数据清洗就需约 **135 万+ A800·h**，未计入主干预训练与后训练 |

更关键的是，公开披露的往往只是最后一次跑通的 Final Run，远未计入前期数倍的架构消融、数据配比试错与人工偏好 DPO / RLHF；在上一篇[洗数据笔记](vlm-data-cleaning.html)里，光喂饱基座的数据漏斗就已经是百万卡时量级。更现实的是收益递减——即便砸下千万美元级算力，旗舰视频基座在自由落体、碰撞、拓扑绕绳等受控物理评测里依然频频失真。对于学界和中小团队而言，从零 Scale 视频基座来硬填物理长尾，在算力与反事实数据获取上几乎没有操作空间。

![离线训练/清洗门槛与推理期算力缩放的同口径对比](assets/blog/why-code2video/fig2-compute-and-testtime.png)

这就引出一个问题：在不重训百亿视频基座的前提下，能不能把物理因果与几何外包给一个算力几乎为零、且数学上精确的工具，而让冻结的视频扩散模型只干它最擅长的事？

## Code / Proxy 为什么有用

把 LLM、可执行 3D 代码（Three.js / Blender）和 Ref2V 模型串起来，就是以近期的 **Code Video Model**（Microsoft Research, 2026）、**Coda-DaVinci**（Ji et al., 2026）和 **VideoRSI**（Chen et al., 2026）为代表的 Code2Video 范式。

我们知道，任意场景理论上都能用代码/Proxy拟合出来，但这理论上成立，工程上不成立。现实世界里有大量高感知熵、低符号结构的现象：人物表情、织物褶皱、飞溅水花、光影焦散。硬用 Three.js / Blender 写代码去拟合这些细节，成本难以估量。

因此 Code2Video 真正的价值是在有限算力下反驳了用代码替代一切，引入离散程序隐变量 $\mathcal{P}$ 做信息论意义上的因子化分工：

$$
p(x \mid c) = \sum_{\mathcal{P}} \underbrace{p_{\mathrm{render}}\!\left(x \mid \mathcal{R}\bigl(\mathcal{E}(\mathcal{P})\bigr),\, c_{\mathrm{app}}\right)}_{\text{冻结 Ref2V：承载高熵像素材质与光影}} \;\cdot\; \underbrace{p_{\mathrm{agent}}(\mathcal{P} \mid c_{\mathrm{dyn}})}_{\text{LLM + 物理引擎：承载低熵 4D 物理因果}}.
$$

其中 $\mathcal{P}$ 是 LLM 生成的可执行 3D 程序，$\mathcal{E}(\mathcal{P}) = \{S(t)\}_{t=0}^{T}$ 是物理引擎步进出的显式 4D 状态轨迹（位置、姿态、网格、接触力、速度、有向距离场），$\mathcal{R}(\cdot)$ 将其渲染为 3D Proxy 视频。推理期的多轮验证与修补，本质上是在离散隐空间 $\mathcal{P}$ 上做带硬约束 $\mathcal{V}(\mathcal{E}(\mathcal{P})) = 1$ 的拒绝采样或迭代 MAP 推理——这件事在连续耦合的 VAE 潜空间 $z$ 上几乎无法实现。

在这个分工下 Code / Proxy 有两项 End-to-End 扩散目前难以替代的优势：

### 1. 离散符号接口 + 精确 4D 监督

和高度耦合的 VAE 潜变量 $z$ 相反，可执行代码给出的是一套**显式、离散、可局部查询的 4D 状态** $S(t)$。只要程序跑一遍，我们就可以对任意物理不变量写出零幻觉、零 Token 成本的程序化校验器 $\mathcal{V}(S)$：

- 刚体接触与穿模深度：$\max_{i \neq j,\, t} \mathrm{penetration}\bigl(\mathcal{M}_i(t), \mathcal{M}_j(t)\bigr) \le \epsilon$；
- 柔体弧长守恒与自碰撞：$\left|\frac{L(t) - L(0)}{L(0)}\right| \le \delta$、最小自间距 $\ge d_{\mathrm{tube}}$；
- 拓扑与守恒量：绳索绕柱累积角度 $\Delta\theta \ge 2\pi$、联通器各容器液面体积守恒。

一旦出错，校验器返回的不是模糊文本，而是带帧号、ID、侵入深度的精确诊断（例如 `f=120: blue4 penetrates blue5 by 0.18m`）。**VideoRSI** 正是靠这种可执行 4D 状态校验替代 2D VLM 裁判，用 RFT 把 27B 开源代码导演模型迭代到了接近闭源旗舰的水平。

这也正好接上了之前那篇[关于 LLM 与世界模型的笔记](video-world-models-llm.html)：**自然语言本身非常擅长长程抽象状态推演，它缺的是把抽象状态落地到优秀视觉效果的接口；当 LLM 改为编写可执行代码、交由物理引擎步进并接收精确的 4D 报错时，长时程抽象规划才算连接物理世界。**

### 2. 成本

而关于 X、xhs 等社区上「代码错了就改，不用让 Diffusion 重新抽卡浪费 token」的论断，其实目前的 C2V 还有较大的成本问题。

一次单视角的复杂物理场景 Agent 迭代往往消耗几 M 到几十 M Token、几十分钟。**Coda-DaVinci** 测过把后端从轻量 Three.js 换成更复杂的 Blender，虽然复杂几何精度更高，但单次迭代的 Agent Token 开销和耗时几乎翻倍。如果只是生成一段「海浪拍打沙滩」的氛围镜头，纯 Diffusion 不到一美元抽一次卡就够了。

所以两种范式的成本差异在于推理期缩放曲线的形态不同（见图 2(b)）：

- **纯 Diffusion（i.i.d. Re-rolling）**：单次便宜，但缺乏定点修改。当任务包含 5 个串联物理子目标、每个子目标独立成功率为 0.5 时，$p \approx 0.03$，盲抽几十次依然难以保证全部命中。
- **Code2Video**：固定起步成本高，需要规划场景、写控制代码，但有 Surgical Locality——第 4 秒第 3 块积木掉下，只需改对应动作窗口的几行代码，其余积木、相机轨和物理参数可以不动。
- **成本曲线的长期趋势**：扩散预训练是千万美元级的沉没成本；而 Code2Video 烧的是推理期 LLM Token。

因此，目前甚至不久的未来内，合理的架构不应该是所有视频都走 Code2Video，而是 Task-Adaptive 的 Routing：低结构约束、高美学纹理需求的镜头直接走纯扩散，只有在面对强 4D 物理/几何与多步因果约束时，才进入 Code2Video 慢思考通路。

## Proxy 到视频扩散

Proxy 极其重要，但把 Proxy 做对并不等于最终视频就万无一失。真正落地跑通端到端管线时，会立刻撞上 Proxy 与冻结 Ref2V 模型之间的瓶颈：

1. **Uncanny Proxy Paradox**：直觉上想把 3D 白模做精致（加光照、高光水体、带皮肤噪点的手臂），成片反而越做越假。原因是当 Proxy 在视觉上落进半写实 CG 区间时，蒸馏的 Ref2V 在首帧未覆盖的区域会直接走注意力捷径，把 Proxy 的质感抄进成片。**Code Video Model** 通过只在去噪早期注入 Proxy 条件来缓解；冻结的 Ref2V 上，则需要 Proxy 维持一定的草图状态。
2. **下游 VAE 上限**：比如在 H3 中，Proxy 最终仍要经过下游 Ref2V 的 $8\times$ 空间 VAE 编码。在 `576p` 分辨率、8 步蒸馏条件下，如果两同色物体严丝合缝叠放，每块在潜空间里只占不到 2 行 latent。即便 Proxy 侧错开同色实例明度，全局 Cross-Attention 仍会把紧贴的同色 token 耦合成一块。

## 结语

回到最初的问题：我们为什么需要 Code2Video？

诚然，从 The Bitter Lesson 的视角看，谁也无法预测如果未来端到端模型靠更大规模的数据或隐空间动力学目标（如 JEPA 类方法）补齐了物理短板，WM 会如何发展。但是，Code2Video 仍有确定性的价值——短期是低算力下把精确物理因果与高质量渲染解耦开的接口，中长期则是零幻觉的校验器与反事实合成数据引擎，能反过来为端到端基座提供物理数据。

在当前 Flow Matching 目标函数天然偏重外观、VAE 潜空间非等变且难以监督的现实约束下，让 LLM 退回到最擅长的符号规划与编程角色，把高频纹理交回给视频扩散模型，低熵结构靠代码闭环、高熵外观靠扩散渲染的混合范式，很可能会在一段时间内成为通往可控物理世界模型最具性价比的桥梁。

## 参考资料

- [Chefer et al., *VideoJAM: Joint Appearance-Motion Representations for Enhanced Motion Generation in Video Models*, 2025](https://arxiv.org/abs/2502.02492)
- [Kang et al., *How Far is Video Generation from World Model: A Physical Law Perspective*, 2024](https://arxiv.org/abs/2411.02385)
- [Einsia AI, *World Models' Last Exam in Physics*, 2026](https://arxiv.org/abs/2610.08791)
- [Bansal et al., *VideoPhy-2: A Challenging Action-Centric Physical Commonsense Evaluation in Video Generation*, 2025](https://arxiv.org/abs/2503.06800)
- [Zhou et al., *Alias-Free Latent Diffusion Models: Improving Fractional Shift Equivariance of Diffusion Latent Space*, 2025](https://arxiv.org/abs/2503.09419)
- [Kouzelis et al., *EQ-VAE: Equivariance Regularized Latent Space for Improved Generative Image Modeling*, 2025](https://arxiv.org/abs/2502.09509)
- [Yao & Wang, *Reconstruction vs. Generation: Taming Optimization Dilemma in Latent Diffusion Models (VA-VAE)*, 2025](https://arxiv.org/abs/2501.01423)
- [Liu et al., *Delving into Latent Spectral Biasing of Video VAEs for Superior Diffusability (SSVAE)*, 2025](https://arxiv.org/abs/2512.05394)
- [Yu et al., *Representation Alignment for Generation (REPA)*, 2024](https://arxiv.org/abs/2410.06940)
- [Agarwal et al. (NVIDIA), *Cosmos World Foundation Model Platform for Physical AI*, 2025](https://arxiv.org/abs/2501.03575)
- [Polyak et al., *Movie Gen: A Cast of Media Foundation Models*, 2024](https://arxiv.org/abs/2410.13720)
- [Wan Team, *Wan: Open and Advanced Large-Scale Video Generative Models*, 2025](https://arxiv.org/abs/2503.20314)
- [HunyuanVideo Team, *HunyuanVideo 1.5 Technical Report*, 2025](https://arxiv.org/abs/2511.18870)
- [Liang et al., *Code Video Model*, Microsoft Research, 2026](https://github.com/code-video-model/CodeVideoModel)
- [Ji et al., *Coda-DaVinci: Reimagining Video Generation with Code2Video*, 2026](https://arxiv.org/abs/2611.26595)
- [Chen et al., *VideoRSI: Verifiable Self-Improvement for Code-to-Video Generation*, 2026](https://arxiv.org/abs/2611.38151)
