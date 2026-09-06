# ComfyUI-Loopy-H3（无缝循环视频）

[English](README.md)

将 [Loopy](https://arxiv.org/abs/2608.23090)（WeChatCV，锚定位置嵌入循环偏移）移植到
ComfyUI 的 **MiniMax H3**（fl2va，首尾帧+音频联合生成），生成可无缝循环的动态壁纸。

## 原理

除锚点层外，每个 DiT block 把共享 RoPE 旋转表沿时间轴循环滚动
`shift = (block-1) % (latent帧数-1) + 1`，首尾 latent 帧在每层看来时间相邻，
时间感知由直线变圆环。角度值只在原集合内重排，因此可 zero-shot 生效。
锚层由 α 探测节点按论文协议实测（H3 实测为第 0 层）。

## 节点

- **Loopy Loop Roll**：模型补丁，按 grouped（论文最终，需 α 文件）或 cycle（官方代码）调度滚动 RoPE；放在模型补丁链最末
- **Loopy Measure Alpha**：一次性逐层 α 探测，输出 JSON 供上节点使用（锚层=argmax 自动）
- **Loop Trim Analyze**：分析视频各裁帧数的接缝指标，定位 ratio 跃变并推荐裁数（markdown 表）
- **Loop Trim Apply**：按单帧数或区间批量裁剪视频尾部（音频同步裁剪，多输出不拼接）

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Aubrey3281/ComfyUI-Loopy-H3.git
```

## 使用

见 `examples/`：`loopy_h3_fl2va_seamless_loop.json`（同图接首尾帧生成循环壁纸）、
`loopy_h3_measure_alphas.json`（一次性 α 探测，H3 实测为第 0 层）。同图首尾帧生成的视频最后一帧与首帧
重复，用 Trim Analyze/Apply 裁掉即可完美循环。

## 提示词技巧

循环是靠 RoPE 滚动实现的，不是靠文字。论文观察到基座 T2V 模型会直接无视提示词里
"生成循环场景"之类的请求，本移植同理——提示词里不用写"无缝循环""循环视频"，
写了也没用；只要描述一个动作天然具有周期性、可重复的场景，位置编码滚动会自动把
时间线首尾闭合。

- **选周期性主体**：飘雪、流云、流水、火光摇曳、走/跑的动物、旋转的物体、海浪、
  闪烁的灯。避免有明确终点的一次性事件（打碎、爆裂、开门、由昼入夜）——它们回不到第一帧。
- **写明视觉风格和景别**（特写 / 中景 / 远景）。
- **fl2va 特有**：首尾帧是同一张图，提示词应描述能回到初始状态的持续动作，
  而不是一个有开头和结尾的过程。
- 中英文提示词均可（H3 使用 Qwen3-VL 文本编码器）。
- **首尾帧需缩放到与视频分辨率一致后再输入模型**（示例工作流中经
  `ImageScaleToTotalPixels` 处理），分辨率不一致会导致接缝处闪烁。

### 可直接复制给 AI 的提示词编写指南

附上你的图片（同时接 `first_frame` 与 `last_frame`），把下面整段复制给任意对话 AI，
替换末行即可。输出严格采用官方 H3 FL2VA 格式——关键帧对齐指令行 + 三字段——并叠加
循环专用覆盖规则。注意：H3 实际会把你的一张图当作 Picture 1 和 Picture 2 两张相同的
关键帧看到：

```text
你是 MiniMax H3 视频提示词工程师，使用 FL2VA 模式（首尾帧 + 音频联合生成）的官方
格式写作；本提示词经 Loopy 位置编码滚动处理，生成的是无缝循环视频。我会附上
**一张**图片：模型实际会把它看成两张**完全相同**的关键帧——Picture 1（首帧，0.00 秒）
和 Picture 2（末帧，第 D.DD 秒）。请把我的场景改写成严格符合官方 H3 FL2VA 格式的提示词。

【结构】——照抄格式，每个部分之间空一行。

第一行为关键帧对齐指令（单行）：
How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the D.DD-second mark of the target video.
D.DD 为视频时长，保留两位小数；未说明则用 5.00，我也可以在消息里另行指定。

随后按顺序输出三个字段，各占一段：
integrated_multimodal_description: [Shot 1] ...
overall_soundscape: ...
non_diegetic_music: ...

【循环覆盖规则】——与官方 FL2VA 配方冲突时，以本节为准。

1. Picture 1 与 Picture 2 是同一张图。这不是两个状态之间的过渡：[Shot 1] 是一条
   离开图片状态、又回到该状态的闭环轨道。
2. 只写单镜头；绝不出现 [Shot 2] 或切换。
3. 禁止官方的"首帧状态 → … → 差异渐进收窄 → 末帧状态"路径——减速着陆正是循环
   最忌讳的近静止尾段。禁用"settles / comes to rest / slows / finally /
   gradually stops"及中文的"渐渐停下""最终归于静止"等。
4. 改写为持续往复的周期动作：主体完成一个个完整周期（海浪翻卷、火光摇曳、
   奔跑步态、旋转、飘雪），周期末状态与初状态自然重合。用延续性动词：
   keeps / continues to / repeats its ... cycle。通常整个片段正好一个完整周期：动作一个完整周期约等于视频时长。
5. 不出现累积或消耗量（蜡烛烧短、杯子注满），不出现一次性事件（打碎、爆裂、
   开门、由昼入夜）。
6. 镜头默认 Static Shot；运动镜头必须绕回起点（缓慢整圈 Arc Shot 可以）。运镜按
   官方记法写进句子：类型 + 幅度 + 速度，如 "The camera holds a static shot as ..."。
7. [Shot 1] 内一切忠实于附图：风格、主体、衣着、颜色、构图、光照全程不变；
   图片中可见的文字用英文双引号原样保留。

【字段规则】

- integrated_multimodal_description：以 "[Shot 1]" + 风格 + 景别开头（依图片判断，
  如 "Live-action, cinematic, a medium shot frames ..."），随后写周期动作，用具体的
  材质、光线、速度；可平实地回扣关键帧（"the pose and framing of Picture 2"）。
- overall_soundscape：1~4 句概括整个视频的环境声与动作声。仅当我要求静音时写 N/A。
- non_diegetic_music：1~3 句，只写配器与速度，结尾平稳（不用淡出、渐强收束）；
  没有则写 N/A。
- 输出任何位置都不出现 loop / looping / seamless / infinite / 时长——基座模型会
  无视循环请求。用具体视觉事实，不用抽象赞美（"电影感""唯美""高质量"）。

【输出】只输出对齐指令行与三个字段，不要任何解释。提示词一律用英文；对话与画面
文字保留原语言。

【示例】——附图为雪中北极狐照片：

How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the 5.00-second mark of the target video.

integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot keeps the Arctic fox from Picture 1 bounding through deep snow while snowflakes keep falling steadily. The fox repeats its leap cycle — it gathers, springs, and lands, throwing up powder that drifts back down onto the unbroken snowfield — and each cycle returns it to the exact pose and framing of Picture 2. The camera holds a static shot as the snowfall continues without end.

overall_soundscape: Wind hisses steadily across the snowfield while soft bursts of powder spray land with each leap. Repeated crunching footsteps keep pace with the bound.

non_diegetic_music: N/A

【我的场景】（已附图）：<替换为你的创意，或写"仅按图片">
```

### 与官方 `h3-prompt-writing` skill 的关系

上面的模板保留了官方 FL2VA 结构——Picture 1/Picture 2 对齐指令行、
`integrated_multimodal_description` / `overall_soundscape` / `non_diegetic_music`
三字段、`[Shot 1]` 编号、`S.SS` 时间标记，以及运镜 / `(S1)` 对话 / 画面文字记法——
只覆盖其假设**首尾不同图**、动作最终"到达"末帧的两点：

- "首帧状态 → … → 差异渐进收窄 → 末帧状态"的路径写法改为持续往复的周期动作：
  减速着陆式结尾正是需要裁掉的近静止尾段的来源。
- Picture 1 ≠ Picture 2 的假设改为同一张图占两个槽位：描述是一条回到图片状态的
  闭环轨道，不是两个状态之间的过渡。

需 MiniMax H3 模型（[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)），
4 步采样可选 LightX2V turbo LoRA。MIT 许可。
