# ComfyUI-Loopy-H3


[中文](README_ZH.md)

Seamless looping video for **MiniMax H3** (fl2va) in ComfyUI — a port of
[Loopy: Seamless Video Loop Generation via Anchored Looping Shift of Positional
Embedding](https://arxiv.org/abs/2608.23090) ([WeChatCV/Loopy](https://github.com/WeChatCV/Loopy)).

Generate dynamic wallpapers that loop perfectly: feed the same image as both the
first and last frame, and let the anchored RoPE shift close the timeline into a circle.

## How it works

The official Loopy implementation (built on Wan2.2) rolls the temporal angle table
of RoPE circularly in every DiT block except an *anchor layer*:

```
shift(block) = 0                            if block == anchor
             = (block - 1) % (f - 1) + 1    otherwise      (f = latent frames)
```

The roll makes the last latent frame temporally adjacent to the first one, turning
the model's linear time perception into a circle. Angle values are only permuted,
never invented, which is why this works zero-shot on a strong base model.

H3 packs `[text | cond | audio | video]` into a single sequence served by **one
shared RoPE rotation table** (computed once per forward, used by all 50 blocks).
The temporal roll therefore becomes a pure **row permutation** of that table:
video rows shift by slot, first/last-frame keyframe rows follow their slots, and
text/ref/audio rows stay fixed. No trigonometry is recomputed and every applied
angle stays inside the trained distribution.

The paper's anchor layer is *measured*, not assumed: roll one layer at a time by
⌊T′/2⌋, rank by normalized output MSE (α), anchor = argmax. The shipped probe
node implements this protocol. For reference: Wan2.2's anchor is layer 0,
HunyuanVideo 1.5's is layer 2, and H3 measures to layer 0 as well.

The paper also compares offset schedules: naive progressively-increasing shifts
(what the official repo code ships) vs **grouped shifting** — splitting layers
into α-balanced contiguous groups with one roll step per group (best zero-shot:
cyclic smoothness 0.9878 vs 0.9818). Both are implemented; grouped is the default.

## Nodes

| Node | What it does |
|---|---|
| **Loopy Loop Roll** (`MiniMaxH3LoopyLoopRoll`) | Model patch: rolls the shared RoPE table per block (grouped or cycle schedule). Place **last** in the model chain, after LoRA/attention/memory patches. |
| **Loopy Measure Alpha** (`MiniMaxH3LoopyMeasureAlpha`) | One-time probe of per-layer temporal control α (paper Eq. 8). Writes a JSON consumed by the roll node; anchor = argmax automatically. |
| **Loop Trim Analyze** (`MiniMaxH3LoopTrimAnalyze`) | VIDEO in: scores every tail-trim count in a range (seam vs typical motion), localizes the largest ratio jump, outputs a markdown table + jump cut + recommended cut. |
| **Loop Trim Apply** (`MiniMaxH3LoopTrimApply`) | VIDEO in: cuts N tail frames (one video) or a range of counts (a batch of videos, no concatenation). Audio is trimmed proportionally. |

## Installation

Clone into `ComfyUI/custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Aubrey3281/ComfyUI-Loopy-H3.git
```

No extra Python dependencies (torch/numpy ship with ComfyUI). The optional
`scripts/loop_export.py` CLI needs a system `ffmpeg`.

## Quick start (seamless wallpaper)

1. Open `examples/loopy_h3_fl2va_seamless_loop.json`.
2. Load any image; it feeds **both** `first_frame` and `last_frame`.
3. Queue (4 steps with the turbo LoRA), then trim the duplicated tail frame —
   the decoded final frame equals the first one and would freeze the loop.
   Use **Loop Trim Analyze** → **Loop Trim Apply** on the decoded video, or the
   CLI below.

### One-time: measure the anchor layer

Open `examples/loopy_h3_measure_alphas.json` and queue (~10 min on 170HX;
fewer sigmas / lower resolution = faster). It writes `output/loopy_h3_alphas.json`
and prints the top layers. Then set `Loopy Loop Roll → alphas` to that path
(`schedule=grouped`, `anchor_block=-1` = argmax). Without alphas the node falls
back to the `cycle` schedule.

### Trim tools

`Loop Trim Analyze` reports, per candidate cut count, the loop-boundary jump
(`seam`) relative to ordinary inter-frame motion (`typical`, the median step):

- `ratio ≈ 1` — the seam looks like ordinary motion (seamless)
- `ratio >> 1` — visible jump; `ratio ≈ 0` — frozen near-duplicate frame

Empirically the good cuts straddle the **largest ratio jump**: the low plateau
before it is the near-static fl2va tail. The node marks that pair and recommends
the better side. Feed the recommended count into **Loop Trim Apply**, or enable
`batch` to render a range of cuts for visual comparison.

### CLI alternative

```bash
python scripts/loop_export.py your_clip.mp4 --compare 0,1,2,3,4 --report-only
```

Drops the duplicated tail, prints the same table with jump localization, and
(optionally without `--report-only`) writes one loop-ready mp4 per cut.

## Prompting tips

The loop is enforced by the rolled RoPE, not by the text. As the paper observes, a base
T2V model ignores a prompt that explicitly requests a looping scene — so don't write
"seamless loop" or "looping video" in the prompt; it adds nothing. Instead, describe a
scene whose motion is naturally periodic and repeatable, and the positional roll closes
the timeline into a circle on its own.

- **Pick cyclic subjects**: falling snow, drifting clouds, flowing water, flickering
  fire, a walking or running animal, a rotating object, ocean waves, blinking lights.
  Avoid one-shot events with a definite end (something shattering or popping, a door
  opening, day turning to night) — they cannot wrap back to the first frame.
- **State the visual style and the shot type** (close-up / medium shot / wide shot).
- **fl2va specifics**: the same image is both the first and last frame, so describe
  ongoing motion that returns to its starting state, not a transition with a beginning
  and an end.
- Chinese and English prompts both work (H3 uses the Qwen3-VL text encoder).
- **Scale the first/last frame to the video resolution** before feeding it to the
  model (the example workflow routes it through `ImageScaleToTotalPixels`); a size
  mismatch makes the loop seam flicker.

### Copy-paste prompt template for AI assistants

Attach your image (it feeds both `first_frame` and `last_frame`), paste the whole block
below into any chat AI, and replace the last line. The output follows the official H3
FL2VA format — keyframe alignment line + the three fields — with loop-specific
overrides. Note that H3 actually sees your single image twice, as Picture 1 *and*
Picture 2:

```text
You write prompts for MiniMax H3 video generation, FL2VA mode (first-and-last-frame
to video with audio), run through Loopy, a positional-embedding roll that closes the
clip into a seamless loop. I attach ONE image; the model receives it TWICE, as
Picture 1 (first frame, 0.00 s) and Picture 2 (last frame, D.DD s) — two identical
keyframes. Rewrite my scene into a prompt in the exact official H3 FL2VA format.

STRUCTURE — copy exactly, one blank line between every part.

Line 1, the keyframe alignment instruction (single line):
How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the D.DD-second mark of the target video.
D.DD is the clip duration with exactly two decimals; use 5.00 unless I state another
duration in my message.

Then the three fields, each its own paragraph, in this order:
integrated_multimodal_description: [Shot 1] ...
overall_soundscape: ...
non_diegetic_music: ...

LOOP OVERRIDES — these replace the official FL2VA recipe where they conflict.

1. Picture 1 and Picture 2 are the SAME image. This is not a transition between two
   states: [Shot 1] is a closed orbit that leaves the image's state and returns to it.
2. Single shot only; never write [Shot 2] or a cut.
3. FORBIDDEN: the official "first-frame state → … → progressively narrowing
   differences → last-frame state" path. A decelerating landing is exactly the
   near-static tail a loop must not have — never write "settles", "comes to rest",
   "slows", "finally", "gradually stops".
4. Write ONGOING PERIODIC motion instead: the subject completes whole cycles (rolling
   waves, flickering flames, gait cycles, rotation, falling snow) whose end state
   coincides with the start state. Use continuing verbs — "keeps", "continues to",
   "repeats its ... cycle". Usually ONE whole cycle spans the clip: pick motion
   whose full cycle takes about the clip duration.
5. No accumulating or depleting quantities (a candle burning down, a glass filling
   up) and no one-shot events (shattering, popping, a door opening, day turning to
   night).
6. Camera: Static Shot by default; a moving camera must wrap back to its starting
   position (a slow full Arc Shot is fine). Write camera motion inside the sentence
   as type + amplitude + speed, e.g. "The camera holds a static shot as ...".
7. Everything in [Shot 1] stays faithful to the attached image: style, subjects,
   clothing, colors, composition and lighting never change. Put any text visible in
   the image in double quotes, verbatim.

FIELD RULES

- integrated_multimodal_description: open with "[Shot 1]" + style + shot type judged
  from the image ("Live-action, cinematic, a medium shot frames ..."), then the
  periodic action with concrete materials, light and speed. Reference the keyframes
  plainly ("the pose and framing of Picture 2").
- overall_soundscape: 1-4 sentences summarizing the ambient and action sounds of the
  video. N/A only if I ask for silence.
- non_diegetic_music: 1-3 sentences, instrumentation and tempo only, a flat ending
  (no fade-out, no crescendo close). N/A if there is none.
- Anywhere in the output, never mention loops ("loop", "seamless", "infinite") or
  durations — the base model ignores loop requests. Concrete facts over abstract
  praise ("cinematic mood", "beautiful", "high quality").

OUTPUT: only the alignment line and the three fields, nothing else, always written
in English; keep dialogue and visible text in their original language.

EXAMPLE — with an arctic-fox-in-snowfall photo attached:

How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the 5.00-second mark of the target video.

integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot keeps the Arctic fox from Picture 1 bounding through deep snow while snowflakes keep falling steadily. The fox repeats its leap cycle — it gathers, springs, and lands, throwing up powder that drifts back down onto the unbroken snowfield — and each cycle returns it to the exact pose and framing of Picture 2. The camera holds a static shot as the snowfall continues without end.

overall_soundscape: Wind hisses steadily across the snowfield while soft bursts of powder spray land with each leap. Repeated crunching footsteps keep pace with the bound.

non_diegetic_music: N/A

MY SCENE (image attached): <replace with your idea, or "just the image">
```

### If you also use the official `h3-prompt-writing` skill

The template above keeps the official FL2VA structure — the Picture 1/Picture 2
alignment line, the `integrated_multimodal_description` / `overall_soundscape` /
`non_diegetic_music` fields, `[Shot 1]` numbering, `S.SS` timing marks, and the
camera-motion / speaker / on-screen-text notation — and only overrides the two parts
that assume **distinct** start/end images and an arrival-style ending:

- Its "first-frame state → … → progressively narrowing differences → last-frame
  state" path is replaced by ongoing periodic motion: the decelerating landing is
  exactly what produces the near-static tail trimmed above.
- Its Picture 1 ≠ Picture 2 assumption becomes the same image in both slots: the
  description is a closed orbit that returns to the image's state, not a transition
  between two states.

## Node parameters (Loopy Loop Roll)

| input | default | meaning |
|---|---|---|
| `enable` | true | passthrough when false |
| `schedule` | grouped | `grouped` (paper, needs alphas) / `cycle` (official code) |
| `alphas` | "" | path to the probe JSON or inline CSV; empty → cycle fallback |
| `anchor_block` | -1 | -1 = auto (argmax α for grouped, layer 0 for cycle) |
| `max_shift` | 0 | cycle only: 0 = uncapped schedule, >0 clamps the roll |
| `roll_cond` | true | roll the first/last keyframe rows with their slots |
| `roll_audio` | false | experimental: roll the target audio timeline too |
| `blocks` | "" | which blocks roll, e.g. `1-49`; empty = all but the anchor |

## Workflows

- `examples/loopy_h3_fl2va_seamless_loop.json` — image → seamless loop (turbo 4-step chain with memory patches)
- `examples/loopy_h3_measure_alphas.json` — one-time α probe,already measured to layer 0

Requires the MiniMax H3 models (DiT `minimax_h3_fl2va`, Qwen3-VL text encoder,
video/audio VAEs) available from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3),
plus the `lightx2v` turbo LoRA for 4-step sampling (optional).

## Credits

- [Loopy](https://arxiv.org/abs/2608.23090) — Dong et al., TOG 2026 (WeChatCV / Tianjin University / HK PolyU)
- [MiniMax H3](https://huggingface.co/Comfy-Org/MiniMax-H3) — MiniMax; ComfyUI core integration

## License

MIT
