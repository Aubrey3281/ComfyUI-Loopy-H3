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

### 与官方 `h3-prompt-writing` skill 的关系

MiniMax 为 H3 提供了覆盖全部 5 种模式的官方提示词 skill。其 FL2VA 指南假设
**首尾不同图**、动作最终"到达"末帧——循环生成以本章为准：

- 不要照搬其"首帧状态 → … → 差异渐进收窄 → 末帧状态"的路径写法：这种减速着陆式
  结尾正是需要裁掉的近静止尾段的来源；循环应写持续往复的周期动作。
- 也不要使用其严格格式（Picture 1/Picture 2 对齐指令行、`integrated_multimodal_description`
  / `overall_soundscape` / `non_diegetic_music` 三字段、`[Shot N]` 编号、`S.SS` 时间标记）。
  该结构面向多镜头叙事；循环是单镜头，只需一段自然语言散文——主体、周期动作、风格、景别。

官方仓库示例提示词：

```text
An Arctic fox leaps nimbly through the snow while hunting, its white fur blending seamlessly with the snowflakes. Realistic style; a scene of winter wildlife.
```

需 MiniMax H3 模型（[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)），
4 步采样可选 LightX2V turbo LoRA。MIT 许可。
