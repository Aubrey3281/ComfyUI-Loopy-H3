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

需 MiniMax H3 模型（[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)），
4 步采样可选 LightX2V turbo LoRA。MIT 许可。
