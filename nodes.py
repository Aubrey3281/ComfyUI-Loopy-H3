"""Loopy (arXiv 2608.23090) anchored looping RoPE shift, ported to MiniMax H3.

Official implementation (WeChatCV/Loopy, Wan2.2): every DiT block except the
anchor rolls the temporal angle table of RoPE circularly,

    shift(block) = 0                          if block == anchor
                 = (block - 1) % (f - 1) + 1  otherwise      (f = latent frames)

which turns the model's temporal perception from a line into a circle: the last
latent frame becomes temporally adjacent to the first one, at a different seam
position per layer, while the anchor layer keeps the unrolled linear prior.

H3 packs [text | cond | audio | video] into one sequence with a single shared
RoPE rotation table computed once per forward and reused by all 50 blocks
(comfy/ldm/minimax/model.py).  The temporal roll is therefore a pure ROW
PERMUTATION of that table:

    video row (slot j, spatial r)  -> row (slot (j + s) % f, spatial r)
    cond row  (slot j, spatial r)  -> same rule, slot from its keyframe position
    text / ref / audio rows        -> identity

All resulting angle values are drawn from the set the base model was trained
on (a permutation, not new angles), which is the key property of the official
torch.roll trick.  Per-block tables are obtained with a single index_select
on the base table - no trig recomputation.
"""

import json
import os

import torch

from comfy_api.latest import io, InputImpl, Types

# H3 temporal grid constants - keep in sync with comfy.ldm.minimax.model
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0

STASH_KEY = "loopy_h3_roll"


def _pixel_ends(latent_t):
    """Exclusive pixel-frame end of each latent token, per H3's 1,4,4,4,4 grid."""
    ends, acc = [], 0
    for k in range(latent_t):
        acc += FRAME_PER_TOKEN[k % 5]
        ends.append(acc)
    return ends  # ends[k] = first pixel frame of token k+1


def _slots_from_t(t_values, video_t0, latent_t):
    """Latent slot of cond tokens given their t coordinates (float tensor).

    t is in rescaled ticks (1 audio-latent tick = 1/40 s); a pixel frame is
    FRAME_RESCALE ticks and token k starts at FRAME_RESCALE * starts[k].
    """
    px = torch.round((t_values - video_t0) / FRAME_RESCALE).to(torch.long).cpu()
    ends = torch.tensor(_pixel_ends(latent_t), dtype=torch.long)
    return torch.searchsorted(ends, px, side="right").clamp_(max=latent_t - 1)


def build_loopy_perm(segments, position_ids, latent_t, shift, seq_len,
                     roll_cond=True, audio_span=None, audio_shift=0):
    """Row permutation of the RoPE table for one temporal roll amount.

    segments: [(start, stop, kind)] from PackedLayout.segments
    position_ids: [S, 3] float tensor matching the layout (only t column read)
    audio_span: (start, stop) of the *target* audio segment or None
    """
    perm = torch.arange(seq_len, dtype=torch.long)

    video_a = video_b = None
    cond_segs = []
    for a, b, kind in segments:
        if kind == "video":
            video_a, video_b = a, b
        elif kind == "cond" and roll_cond:
            cond_segs.append((a, b))

    if video_a is None:
        return perm
    frame_rows = (video_b - video_a) // latent_t
    f = latent_t

    # video rows: row = a + j * frame_rows + r  ->  a + ((j + shift) % f) * frame_rows + r
    jr = torch.arange(f * frame_rows)
    j = jr // frame_rows
    perm[video_a + jr] = video_a + ((j + shift) % f) * frame_rows + (jr % frame_rows)

    # cond rows (fl2va keyframes / AddGuide anchors): recover each token's slot
    # from its t coordinate, then follow the video roll
    t0 = position_ids[video_a, 0]
    for a, b in cond_segs:
        n = b - a
        vt = n // frame_rows
        t_tok = position_ids[a:a + vt * frame_rows:frame_rows, 0]
        slots = _slots_from_t(t_tok, t0, f)
        jj = torch.arange(vt * frame_rows)
        jt = jj // frame_rows
        tgt = (slots[jt] + shift) % f
        perm[a + jj] = video_a + tgt * frame_rows + (jj % frame_rows)

    # optional: roll the target audio timeline along the same circle
    if audio_span is not None and audio_shift:
        a, b = audio_span
        at = (b - a) // 2
        if at > 1:
            k = torch.arange(at)
            rolled = (k + audio_shift) % at
            perm[a + k] = a + rolled
            perm[a + at + k] = a + at + rolled

    return perm


def shift_of_block(block_idx, anchor_block, latent_t, max_shift):
    if block_idx == anchor_block or latent_t < 3:
        return 0
    s = (block_idx - 1) % (latent_t - 1) + 1
    if max_shift and max_shift > 1:
        s = min(s, max_shift)
    return s


def parse_alphas(text, num_blocks):
    """Accept inline CSV or a path to JSON ({"alphas": [...]}) from the probe node."""
    if text is None or not str(text).strip():
        return None
    t = str(text).strip()
    if t.endswith(".json") or "/" in t or os.sep in t:
        try:
            with open(t) as f:
                data = json.load(f)
        except OSError:
            print("[LoopyH3] alphas file unreadable, using cycle schedule:", t)
            return None
        vals = data["alphas"] if isinstance(data, dict) else data
    else:
        vals = [float(x) for x in t.split(",")]
    vals = [float(v) for v in vals][:num_blocks]
    if len(vals) < num_blocks:
        vals += [0.0] * (num_blocks - len(vals))
    return vals


def build_grouped_schedule(alphas, num_blocks, latent_t, anchor_block):
    """Paper Eqs. 10-13 (Grouped Shifting): split the rolling blocks into
    contiguous groups with approximately equal alpha sums (greedy nearest-
    target, every group non-empty so every nonzero seam position is attended),
    then give group j the roll j+1 - the unit-step monotone schedule with the
    anchor group pinned at 0.

    Returns {block: roll_amount}. anchor_block < 0 -> argmax(alphas).
    """
    a = [max(float(v), 0.0) for v in alphas]
    anchor = max(range(num_blocks), key=lambda i: a[i]) if anchor_block < 0 else min(anchor_block, num_blocks - 1)
    roll = [i for i in range(num_blocks) if i != anchor]
    k_groups = min(latent_t - 1, len(roll))
    if k_groups < 1:
        return {}

    total = sum(a[i] for i in roll) or 1.0
    sched = {}
    i = 0
    consumed = 0.0
    for j in range(k_groups):
        target = (j + 1) / k_groups * total - consumed  # cumulative-aware
        members = [roll[i]]
        acc = a[roll[i]]
        i += 1
        extra_avail = (len(roll) - i) - (k_groups - (j + 1))  # keep >=1 per later group
        while extra_avail > 0 and abs(acc + a[roll[i]] - target) <= abs(acc - target):
            members.append(roll[i])
            acc += a[roll[i]]
            i += 1
            extra_avail -= 1
        consumed += acc
        for b in members:
            sched[b] = j + 1
    # leftover layers (when latent_t-1 > groupable) pile onto the last group
    for b in roll[i:]:
        sched[b] = k_groups
    return sched


def _audio_shift_for(shift, latent_t, audio_t):
    """Tick offset of video slot `shift`, mapped onto the audio latent grid."""
    if shift <= 0 or audio_t <= 1:
        return 0
    starts = [0] + _pixel_ends(latent_t)[:-1]
    ticks = int(round(FRAME_RESCALE * starts[shift % latent_t]))
    return ticks % audio_t


class _LoopyConfig:
    def __init__(self, schedule, alphas, anchor_block, max_shift, roll_cond,
                 roll_audio, blocks, num_blocks):
        self.schedule = schedule          # "cycle" (official code) | "grouped" (paper)
        self.alphas = alphas              # per-block temporal control alpha or None
        self.anchor_block = anchor_block if anchor_block >= 0 else (
            max(range(num_blocks), key=lambda i: alphas[i])
            if (schedule == "grouped" and alphas) else 0)
        self.max_shift = max_shift
        self.roll_cond = roll_cond
        self.roll_audio = roll_audio
        self.blocks = blocks              # set of block indices or None (= all)
        self.num_blocks = num_blocks
        self.plans = {}                   # signature -> {"shift_of_block": dict, "perms": dict}


def _make_plan(cfg, layout, device):
    latent_t = layout.signature[1]
    audio_span = None
    for a, b, kind in layout.segments:
        if kind == "audio":
            audio_span = (a, b)

    if cfg.schedule == "grouped" and cfg.alphas:
        shift_map = build_grouped_schedule(cfg.alphas, cfg.num_blocks, latent_t, cfg.anchor_block)
    else:
        shift_map = {i: shift_of_block(i, cfg.anchor_block, latent_t, cfg.max_shift)
                     for i in range(cfg.num_blocks)}

    shift_of_block_map = {}
    perms = {}
    for i, s in shift_map.items():
        if cfg.blocks is not None and i not in cfg.blocks:
            continue
        if not s or latent_t < 3:
            continue
        shift_of_block_map[i] = s
        if s not in perms:
            a_shift = _audio_shift_for(s, latent_t, (audio_span[1] - audio_span[0]) // 2) \
                if (cfg.roll_audio and audio_span) else 0
            perms[s] = build_loopy_perm(
                layout.segments, layout.position_ids.to(device), latent_t, s,
                layout.seq_len, roll_cond=cfg.roll_cond,
                audio_span=audio_span if cfg.roll_audio else None,
                audio_shift=a_shift).to(device)
    return {"shift_of_block": shift_of_block_map, "perms": perms}


def _install_plan(transformer_options, x, context, minimax_payload, cfg):
    payload = minimax_payload or {}
    video_x, audio_x = x[0], x[1]
    signature = (
        context.shape[1],
        video_x.shape[2],
        -(-video_x.shape[3] // 2) * 2,
        -(-video_x.shape[4] // 2) * 2,
        audio_x.shape[-1],
    )
    plan = cfg.plans.get(signature)
    if plan is None:
        layout = payload.get("layout")
        if layout is None or tuple(layout.signature) != tuple(signature):
            from comfy.ldm.minimax.model import PackedLayout
            layout = PackedLayout(*signature,
                                  keyframes=payload.get("keyframes"),
                                  refs=payload.get("refs"))
        plan = _make_plan(cfg, layout, video_x.device)
        cfg.plans[signature] = plan
    transformer_options[STASH_KEY] = plan
    return plan


def _make_forward_injector(original_forward, cfg, num_blocks):

    def forward(x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        if isinstance(transformer_options, dict):
            try:
                _install_plan(transformer_options, x, context, minimax_payload, cfg)
            except Exception as e:  # never break generation on a patch error
                print("[LoopyH3] roll plan unavailable, running unrolled:", repr(e))
                transformer_options[STASH_KEY] = None
        return original_forward(x, timestep, context, transformer_options,
                                minimax_payload=minimax_payload, **kwargs)

    forward._loopy_h3_fallback = original_forward
    forward._loopy_h3_cfg = cfg
    forward._loopy_h3_num_blocks = num_blocks
    return forward


def _make_block_replacement(block_idx, previous):
    """Wrap a DiT block call, swapping in the rolled RoPE table.

    The shift depends on the latent frame count, which is only known once the
    packed layout exists, so it is read from the stashed plan at forward time.
    Chains transparently over any previously registered ("double_block", i)
    replacement (e.g. third-party memory patches): we rewrite rope_freqs first,
    then delegate.
    """

    def replacement(args, options):
        plan = (args.get("transformer_options") or {}).get(STASH_KEY)
        table = args.get("rope_freqs")
        shift = plan["shift_of_block"].get(block_idx) if plan else None
        perm = plan["perms"].get(shift) if (plan and shift) else None
        if table is not None and perm is not None and table.shape[1] == perm.shape[0]:
            args = dict(args)
            args["rope_freqs"] = torch.index_select(table, 1, perm)
        if previous is not None:
            return previous(args, options)
        orig = options.get("original_block")
        if orig is None:
            raise RuntimeError("LoopyH3 block replacement needs original_block")
        return orig(args)

    return replacement


def _parse_blocks(spec, count):
    """Parse "0-3,47,-1" into absolute block indices; "" / None -> all."""
    if spec is None or str(spec).strip() == "":
        return None
    out = set()
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        bits = part.split("-")
        if len(bits) == 1:
            first = last = int(bits[0])
        elif len(bits) == 2 and bits[0] != "":
            first, last = int(bits[0]), int(bits[1])
        else:  # "-1"
            first = last = int(part)
        first = first if first >= 0 else count + first
        last = last if last >= 0 else count + last
        if first > last:
            first, last = last, first
        out.update(range(max(first, 0), min(last, count - 1) + 1))
    return out


def apply_loopy_roll(model, schedule="grouped", alphas="", anchor_block=-1,
                     max_shift=0, roll_cond=True, roll_audio=False, blocks=""):
    m = model.clone()

    diffusion_model = m.get_model_object("diffusion_model")
    num_blocks = len(diffusion_model.blocks)

    alpha_list = parse_alphas(alphas, num_blocks)
    if schedule == "grouped" and not alpha_list:
        print("[LoopyH3] grouped schedule needs alphas (probe JSON or CSV); "
              "falling back to the official code's cycle schedule")
        schedule = "cycle"

    cfg = _LoopyConfig(schedule, alpha_list, anchor_block, max_shift, roll_cond,
                       roll_audio, _parse_blocks(blocks, num_blocks), num_blocks)

    model_forward = m.get_model_object("diffusion_model._forward")
    if hasattr(model_forward, "_loopy_h3_fallback"):
        model_forward = model_forward._loopy_h3_fallback
    m.add_object_patch("diffusion_model._forward",
                       _make_forward_injector(model_forward, cfg, num_blocks))

    to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
    patches_replace = to.get("patches_replace", {}).copy()
    dit = patches_replace.get("dit", {}).copy()
    installed = 0
    for i in range(num_blocks):
        if cfg.blocks is not None and i not in cfg.blocks:
            continue
        if i == cfg.anchor_block:
            continue
        dit[("double_block", i)] = _make_block_replacement(i, dit.get(("double_block", i)))
        installed += 1
    patches_replace["dit"] = dit
    to["patches_replace"] = patches_replace
    return m


class MiniMaxH3LoopyLoopRoll:
    """Loopy anchored looping RoPE shift for MiniMax H3 (arXiv 2608.23090).

    Two schedules:
    - grouped (paper Eqs. 10-13, best zero-shot): blocks are split into
      alpha-balanced contiguous groups, one roll step per group, anchor group
      unshifted. Needs per-block temporal control alphas (run
      MiniMaxH3LoopyMeasureAlpha once, feed its JSON path here).
    - cycle (official released code): shift = (block-1) % (latent_frames-1) + 1
      with block `anchor_block` unshifted (Wan2.2's measured anchor is layer 0).

    Place AFTER all other model patches (LoRA, memory/attention patches) so the
    rolled RoPE table flows through them. Feed the same image as both the first
    and last keyframe for a seamless wallpaper loop.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enable": ("BOOLEAN", {"default": True}),
                "schedule": (["grouped", "cycle"], {"default": "grouped",
                            "tooltip": "grouped = paper's final alpha-balanced schedule (needs alphas); cycle = official released code schedule"}),
                "alphas": ("STRING", {"default": "",
                           "tooltip": "Per-block alphas: path to the probe node's JSON or inline CSV. Empty + grouped -> falls back to cycle"}),
                "anchor_block": ("INT", {"default": -1, "min": -1, "max": 127,
                                 "tooltip": "-1 = auto: argmax(alphas) for grouped, layer 0 for cycle (Wan2.2's measured anchor)"}),
                "max_shift": ("INT", {"default": 0, "min": 0, "max": 4096,
                              "tooltip": "cycle mode only: 0 = uncapped official schedule; >0 clamps the roll amount"}),
                "roll_cond": ("BOOLEAN", {"default": True,
                                          "tooltip": "Roll first/last-frame keyframe rows together with their video slots"}),
                "roll_audio": ("BOOLEAN", {"default": False,
                                           "tooltip": "Experimental: also circularly roll the target audio timeline"}),
                "blocks": ("STRING", {"default": "",
                                      "tooltip": "Which blocks roll, e.g. '1-49'. Empty = all blocks except the anchor"}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "execute"
    CATEGORY = "model/patch/minimax"

    def execute(self, model, enable, schedule, alphas, anchor_block, max_shift,
                roll_cond, roll_audio, blocks):
        if not enable:
            return (model,)
        return (apply_loopy_roll(model, schedule=schedule, alphas=alphas,
                                 anchor_block=anchor_block, max_shift=max_shift,
                                 roll_cond=roll_cond, roll_audio=roll_audio,
                                 blocks=blocks),)


class MiniMaxH3LoopyMeasureAlpha:
    """Probe per-layer temporal control alpha_l on H3 (paper Sec. 3.2, Eq. 8).

    For each DiT block, run one forward with ONLY that block's RoPE rolled by
    floor(latent_t * roll_frac) (default half the timeline), everything else
    unshifted; alpha_l = mean normalized MSE of the video velocity vs the base
    forward, averaged over the listed sigmas. Writes a JSON that
    MiniMaxH3LoopyLoopRoll consumes directly. One-time GPU job (~1 + blocks
    forwards per sigma).

    The probe latents are pure scaled noise - the paper averages over real
    generations, but alpha_l is a relative measurement, so this approximation
    only shifts absolute values, not the ranking that picks the anchor.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "latent": ("LATENT", {"tooltip": "AV latent from MiniMaxH3ImageToVideo / EmptyMiniMaxH3LatentAV"}),
                "sigmas": ("STRING", {"default": "1.0,0.5,0.2",
                           "tooltip": "Probe noise levels, averaged like the paper's timestep average"}),
                "roll_frac": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05,
                              "tooltip": "Roll amount as a fraction of the latent timeline (paper: 1/2)"}),
                "seed": ("INT", {"default": 0}),
                "output_name": ("STRING", {"default": "loopy_h3_alphas.json"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("alphas_path",)
    FUNCTION = "execute"
    CATEGORY = "model/patch/minimax"
    OUTPUT_NODE = True

    def execute(self, model, conditioning, latent, sigmas, roll_frac, seed, output_name):
        import torch
        import folder_paths

        num_blocks = len(model.get_model_object("diffusion_model").blocks)
        cond = conditioning[0]
        context = cond[0]
        payload_obj = (cond[1] or {}).get("minimax_payload")
        payload = getattr(payload_obj, "cond", payload_obj)
        payload = dict(payload or {})
        payload["layout"] = None  # rebuild under our own signature

        samples = latent["samples"]
        video_lat, audio_lat = samples.tensors[0], samples.tensors[1]
        latent_t = video_lat.shape[2]
        shift = int(latent_t * roll_frac)
        if shift < 1:
            raise ValueError("latent timeline too short to roll")

        m = model.clone()
        state = {"layer": -1, "perm": None}

        def injector(original_forward):
            def forward(x, timestep, context, transformer_options={}, minimax_payload=None, **kw):
                p = minimax_payload or {}
                video_x = x[0]
                sig = (context.shape[1], video_x.shape[2],
                       -(-video_x.shape[3] // 2) * 2, -(-video_x.shape[4] // 2) * 2,
                       x[1].shape[-1])
                layout = p.get("layout")
                if layout is None or tuple(layout.signature) != tuple(sig):
                    from comfy.ldm.minimax.model import PackedLayout
                    layout = PackedLayout(*sig, keyframes=p.get("keyframes"), refs=p.get("refs"))
                if state["layer"] >= 0:
                    state["perm"] = build_loopy_perm(
                        layout.segments, layout.position_ids.to(video_x.device),
                        layout.signature[1], shift, layout.seq_len).to(video_x.device)
                else:
                    state["perm"] = None
                transformer_options["loopy_h3_probe"] = state
                return original_forward(x, timestep, context, transformer_options,
                                        minimax_payload=minimax_payload, **kw)
            return forward

        model_forward = m.get_model_object("diffusion_model._forward")
        if hasattr(model_forward, "_loopy_h3_fallback"):
            model_forward = model_forward._loopy_h3_fallback
        m.add_object_patch("diffusion_model._forward", injector(model_forward))

        to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
        pr = to.get("patches_replace", {}).copy()
        dit_repl = pr.get("dit", {}).copy()
        for i in range(num_blocks):
            def make_repl(idx):
                def repl(args, options):
                    st = (args.get("transformer_options") or {}).get("loopy_h3_probe")
                    table, perm = args.get("rope_freqs"), st["perm"] if st else None
                    if st and st["layer"] == idx and table is not None and perm is not None \
                            and table.shape[1] == perm.shape[0]:
                        args = dict(args)
                        args["rope_freqs"] = torch.index_select(table, 1, perm)
                    return options["original_block"](args)
                return repl
            dit_repl[("double_block", i)] = make_repl(i)
        pr["dit"] = dit_repl
        to["patches_replace"] = pr

        options = m.model_options["transformer_options"]
        sigma_list = [float(s) for s in str(sigmas).split(",") if s.strip()]

        import comfy.model_management
        dev = m.load_device
        # mount object patches + load weights to GPU exactly like prepare_sampling
        comfy.model_management.load_models_gpu([m])
        try:
            dit = m.get_model_object("diffusion_model")
            compute_dtype = getattr(dit, "dtype", None) or torch.float16
            context_dev = context.to(device=dev, dtype=compute_dtype)

            def run(sigma, layer):
                gen = torch.Generator(device="cpu").manual_seed(seed)
                nv = torch.randn(video_lat.shape, generator=gen, dtype=torch.float32).to(dev)
                na = torch.randn(audio_lat.shape, generator=gen, dtype=torch.float32).to(dev)
                state["layer"] = layer
                options["sigmas"] = t = torch.tensor([sigma * 1000.0], device=dev)
                with torch.inference_mode():
                    out = dit([sigma * nv, sigma * na], t, context_dev, options,
                              minimax_payload=payload)
                return out[0].float()

            total_fwd = len(sigma_list) * (num_blocks + 1)
            done_fwd = [0]

            def progress(tag):
                done_fwd[0] += 1
                if done_fwd[0] % 10 == 0 or done_fwd[0] == total_fwd:
                    print(f"[LoopyH3] alpha probe: forward {done_fwd[0]}/{total_fwd} ({tag})")

            alphas = [0.0] * num_blocks
            out_dir = folder_paths.get_output_directory()
            path = os.path.join(out_dir, output_name)
            os.makedirs(os.path.dirname(path) or out_dir, exist_ok=True)

            def write_json(progressive_n):
                # alpha is a relative measure: intermediate means stay usable,
                # so flush after every sigma instead of only at the very end
                vals = [a / progressive_n for a in alphas]
                anchor = max(range(num_blocks), key=lambda i: vals[i])
                with open(path, "w") as f:
                    json.dump({"alphas": vals, "anchor": anchor,
                               "num_blocks": num_blocks, "latent_t": latent_t,
                               "probe_shift": shift, "sigmas": sigma_list[:progressive_n],
                               "seed": seed, "complete": progressive_n == len(sigma_list)}, f, indent=1)
                return anchor, vals

            for si, sigma in enumerate(sigma_list):
                base = run(sigma, -1)
                progress(f"sigma {si + 1}/{len(sigma_list)} base")
                base_norm = float(base.pow(2).sum()) + 1e-12
                for l in range(num_blocks):
                    out = run(sigma, l)
                    alphas[l] += float((out - base).pow(2).sum()) / base_norm
                    progress(f"sigma {si + 1}/{len(sigma_list)} layer {l}")
                write_json(si + 1)
        finally:
            # free VRAM; tolerate API differences across ComfyUI builds, and
            # never let cleanup failure discard the computed alphas
            try:
                comfy.model_management.unload_all_models()
            except Exception as e:
                print("[LoopyH3] VRAM cleanup skipped:", repr(e))
        anchor, alphas = write_json(len(sigma_list))

        anchor = max(range(num_blocks), key=lambda i: alphas[i])
        top = sorted(range(num_blocks), key=lambda i: -alphas[i])[:5]
        print("[LoopyH3] alpha probe done. top-5 layers:",
              [(i, round(alphas[i], 5)) for i in top], "anchor =", anchor)
        return (path,)


def _verdict(ratio):
    if ratio < 0.6:
        return "duplicate-ish tail"
    return "seamless" if ratio < 1.6 else ("good" if ratio < 2.5 else "visible seam")


def _analyze_cuts(images, cuts, pbar=None):
    """Ratio-jump localization over enumerated cut counts (mirrors
    scripts/loop_export.py run_compare): seam/typical/ratio per cut, dev =
    |ratio-1| (+ penalty for frozen tails), best = smaller-dev side of the
    largest consecutive ratio jump, global dev minimum as fallback.

    Returns (rows, jump_lo_cut, best_cut): rows = list of dicts.
    """
    n = images.shape[0]
    scale = float(images.shape[1] * images.shape[2] * images.shape[3]) ** 0.5
    flat = images.reshape(n, -1).float()
    steps = (flat[1:] - flat[:-1]).norm(dim=1) / scale
    # quantile(0.5) = np.median (mean of the two middles); torch.median would
    # return the lower middle for even-length inputs and bias `typical`
    typical = float(torch.quantile(steps, 0.5)) if steps.numel() else 0.0
    seam0 = float((flat[-1] - flat[0]).norm()) / scale

    rows = []
    for c in cuts:
        seam, typ = seam0, typical
        if c:
            sub = images[:n - c]
            s = float(sub.shape[1] * sub.shape[2] * sub.shape[3]) ** 0.5
            fs = sub.reshape(n - c, -1).float()
            st = (fs[1:] - fs[:-1]).norm(dim=1) / s
            typ = float(torch.quantile(st, 0.5)) if st.numel() else 0.0
            seam = float((fs[-1] - fs[0]).norm()) / s
        ratio = seam / typ if typ > 1e-6 else float("inf")
        dev = abs(ratio - 1.0) if ratio == ratio else float("inf")
        if ratio < 0.25:
            dev += 5.0
        rows.append({"cut": c, "frames": n - c, "seam": seam, "typical": typ,
                     "ratio": ratio, "dev": dev, "verdict": _verdict(ratio)})
        if pbar is not None:
            pbar.update(1)

    jump = None
    for i in range(len(rows) - 1):
        d = rows[i + 1]["ratio"] - rows[i]["ratio"]
        if jump is None or d > jump[0]:
            jump = (d, i)
    if jump is not None and jump[0] >= 0.1:
        lo, hi = rows[jump[1]], rows[jump[1] + 1]
        best = min(lo, hi, key=lambda r: r["dev"])
        jump_cut = lo["cut"]
    else:
        best = min(rows, key=lambda r: r["dev"])
        jump_cut = -1
    return rows, jump_cut, best["cut"]


def _markdown_table(rows, jump_cut, best_cut):
    lines = [
        "| cut | frames | seam | typical | ratio | dev | verdict |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        mark = ""
        if r["cut"] == jump_cut:
            mark = " ← jump"
        elif jump_cut >= 0 and r["cut"] == jump_cut + 1:
            mark = " ← jump+1"
        if r["cut"] == best_cut:
            mark += " ★ best"
        lines.append(f"| {r['cut']} | {r['frames']} | {r['seam']:.4f} | "
                     f"{r['typical']:.4f} | {r['ratio']:.2f} | {r['dev']:.2f} | "
                     f"{r['verdict']}{mark} |")
    if jump_cut >= 0:
        lo = next(r for r in rows if r["cut"] == jump_cut)
        hi = next(r for r in rows if r["cut"] == jump_cut + 1)
        lines.append(f"\nratio jump: cut {lo['cut']} → {hi['cut']} "
                     f"({lo['ratio']:.2f} → {hi['ratio']:.2f}) — good cuts straddle it")
    else:
        lines.append("\nno pronounced ratio jump; ranked by dev")
    lines.append(f"\n**best cut: {best_cut}**")
    return "\n".join(lines)


class MiniMaxH3LoopTrimAnalyze(io.ComfyNode):
    """Analyze tail-trim counts for a seamless loop (VIDEO in, markdown out).

    Enumerates cut counts in [min_cut, max_cut], measures each variant's loop
    seam against ordinary motion (optionally on a downscaled copy for speed),
    localizes the largest ratio jump (the good cuts straddle it: the low
    plateau before it is the near-static fl2va tail) and recommends the
    smaller-dev side. Mirrors scripts/loop_export.py --compare.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LoopTrimAnalyze",
            display_name="Loop Trim Analyze (Loopy-H3)",
            category="video/analysis",
            inputs=[
                io.Video.Input("video"),
                io.Int.Input("min_cut", default=0, min=0, max=4096, step=1),
                io.Int.Input("max_cut", default=20, min=0, max=4096, step=1),
                io.Float.Input("downscale", default=0.5, min=0.05, max=1.0, step=0.05,
                               tooltip="Analyze on a downscaled copy (bilinear) to speed up; metrics are scale-invariant"),
            ],
            outputs=[
                io.String.Output(display_name="markdown_table"),
                io.Int.Output(display_name="jump_cut", tooltip="First cut of the largest ratio-jump pair (-1 = none)"),
                io.Int.Output(display_name="best_cut"),
            ],
        )

    @classmethod
    def execute(cls, video, min_cut, max_cut, downscale) -> io.NodeOutput:
        import torch.nn.functional as F
        from comfy.utils import ProgressBar

        components = video.get_components()
        images = components.images
        n = int(images.shape[0])
        if n < 8:
            raise ValueError(f"need at least 8 frames, got {n}")
        lo = max(0, min(int(min_cut), int(max_cut)))
        hi = min(n - 4, max(int(min_cut), int(max_cut)))
        cuts = list(range(lo, hi + 1))

        scale = float(min(max(float(downscale), 0.05), 1.0))
        if scale < 1.0:
            nh = max(8, int(images.shape[1] * scale) // 2 * 2)
            nw = max(8, int(images.shape[2] * scale) // 2 * 2)
            images = F.interpolate(images.permute(0, 3, 1, 2), size=(nh, nw),
                                   mode="bilinear", align_corners=False).permute(0, 3, 1, 2)

        pbar = ProgressBar(len(cuts))
        rows, jump_cut, best_cut = _analyze_cuts(images, cuts, pbar=pbar)
        table = _markdown_table(rows, jump_cut, best_cut)
        print(f"[LoopyH3] trim analyze: {len(cuts)} cuts on {n}f "
              f"(downscale {scale:.2f}) -> best {best_cut}, jump {jump_cut}")
        return io.NodeOutput(table, int(jump_cut), int(best_cut))


class MiniMaxH3LoopTrimApply(io.ComfyNode):
    """Cut tail frames from a loop clip: one video or a batch of variants.

    batch=False cuts exactly `cut` frames. batch=True emits one VIDEO per cut
    count in [min_cut, max_cut] (no concatenation - downstream nodes run once
    per output). Audio is trimmed proportionally to keep sync.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LoopTrimApply",
            display_name="Loop Trim Apply (Loopy-H3)",
            category="video/analysis",
            inputs=[
                io.Video.Input("video"),
                io.Int.Input("cut", default=0, min=0, max=4096, step=1,
                             tooltip="Tail frames to drop when batch is off"),
                io.Int.Input("min_cut", default=0, min=0, max=4096, step=1,
                             tooltip="Batch range start"),
                io.Int.Input("max_cut", default=8, min=0, max=4096, step=1,
                             tooltip="Batch range end (inclusive)"),
                io.Boolean.Input("batch", default=False,
                                 tooltip="Off: one video cut by `cut`. On: one video per cut in [min_cut, max_cut]"),
            ],
            outputs=[
                io.Video.Output(display_name="video", is_output_list=True),
            ],
        )

    @classmethod
    def execute(cls, video, cut, min_cut, max_cut, batch) -> io.NodeOutput:
        from fractions import Fraction
        from comfy.utils import ProgressBar

        components = video.get_components()
        images = components.images
        n = int(images.shape[0])
        fps = float(components.frame_rate) if components.frame_rate else 24.0

        if batch:
            lo = max(0, min(int(min_cut), int(max_cut)))
            hi = min(n - 4, max(int(min_cut), int(max_cut)))
            cut_list = list(range(lo, hi + 1))
        else:
            cut_list = [max(0, min(int(cut), n - 4))]

        audio = components.audio
        sr = None
        if audio is not None:
            sr = int(audio["sample_rate"])

        pbar = ProgressBar(len(cut_list))
        outs = []
        for c in cut_list:
            imgs = images[:n - c] if c else images
            aud = audio
            if c and audio is not None:
                keep = min(int(audio["waveform"].shape[-1]),
                           int((sr / fps) * (n - c)))
                aud = {"waveform": audio["waveform"][..., :keep].clone(),
                       "sample_rate": sr}
            outs.append(InputImpl.VideoFromComponents(Types.VideoComponents(
                images=imgs, audio=aud, frame_rate=components.frame_rate,
                metadata=components.metadata)))
            pbar.update(1)
            print(f"[LoopyH3] trim apply: cut {c} -> {n - c} frames")
        return io.NodeOutput(outs)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3LoopyLoopRoll": MiniMaxH3LoopyLoopRoll,
    "MiniMaxH3LoopyMeasureAlpha": MiniMaxH3LoopyMeasureAlpha,
    "MiniMaxH3LoopTrimAnalyze": MiniMaxH3LoopTrimAnalyze,
    "MiniMaxH3LoopTrimApply": MiniMaxH3LoopTrimApply,
}

__all__ = ["NODE_CLASS_MAPPINGS"]

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3LoopyLoopRoll": "Loopy Loop Roll (Loopy-H3)",
    "MiniMaxH3LoopyMeasureAlpha": "Loopy Measure Alpha (Loopy-H3)",
    "MiniMaxH3LoopTrimAnalyze": "Loop Trim Analyze (Loopy-H3)",
    "MiniMaxH3LoopTrimApply": "Loop Trim Apply (Loopy-H3)",
}
