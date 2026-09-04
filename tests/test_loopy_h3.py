"""CPU-only unit tests for the Loopy->H3 port (no GPU inference needed).

Run:  python3 tests/test_loopy_h3.py
"""
import json
import math
import os
import sys
from collections import Counter
from fractions import Fraction

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                              # node package
sys.path.insert(0, "/home/aubrey/Programs/ComfyUI")   # comfy (PackedLayout)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("loopy_h3_nodes", os.path.join(ROOT, "nodes.py"))
L = _ilu.module_from_spec(_spec)
sys.modules["loopy_h3_nodes"] = L
_spec.loader.exec_module(L)

FRAME_PER_TOKEN = L.FRAME_PER_TOKEN
FRAME_RESCALE = L.FRAME_RESCALE
build_loopy_perm = L.build_loopy_perm
shift_of_block = L.shift_of_block
_slots_from_t = L._slots_from_t
_pixel_ends = L._pixel_ends
build_grouped_schedule = L.build_grouped_schedule
parse_alphas = L.parse_alphas
_analyze_cuts = L._analyze_cuts
_markdown_table = L._markdown_table

PASS = []


def check(name, cond):
    PASS.append((name, bool(cond)))
    print(("PASS" if cond else "FAIL"), name)
    if not cond:
        raise AssertionError(name)


class FakeLayout:
    def __init__(self, seq_len, segments, position_ids, latent_t):
        self.seq_len = seq_len
        self.segments = segments
        self.position_ids = position_ids
        self.signature = (0, latent_t, 0, 0, 0)


# 1. shift schedule == official Loopy formula (block 0 anchor)
f = 37
check("anchor block 0 has shift 0", shift_of_block(0, 0, f, 0) == 0)
official = [(i - 1) % (f - 1) + 1 for i in range(1, 50)]
check("shifts of blocks 1..49 == official formula",
      [shift_of_block(i, 0, f, 0) for i in range(1, 50)] == official)
check("max_shift clamp", shift_of_block(5, 0, f, 4) == 4)
check("tiny latent disables", all(shift_of_block(i, 0, 2, 0) == 0 for i in range(5)))

# 2. slot mapping of pixel frames on the 1,4,4,4,4 grid
check("pixel span grid sums to 124",
      _pixel_ends(37)[-1] == sum(FRAME_PER_TOKEN[k % 5] for k in range(37)) == 124)
check("slot(0)=0 first keyframe", int(_slots_from_t(torch.tensor([0.0]), 0.0, 37)) == 0)
check("slot(123)=36 last keyframe",
      int(_slots_from_t(torch.tensor([FRAME_RESCALE * 123]), 0.0, 37)) == 36)
check("slot(17)=5 cycle restart",
      int(_slots_from_t(torch.tensor([FRAME_RESCALE * 17]), 0.0, 37)) == 5)

# 3. Wan-equivalence: uniform-grid roll semantics
f_w, R = 8, 4
seq = f_w * R
t_vals = torch.arange(f_w, dtype=torch.float64)
pos = torch.zeros(seq, 3, dtype=torch.float64)
for j in range(f_w):
    for r in range(R):
        pos[j * R + r, 0] = t_vals[j]
        pos[j * R + r, 1] = r
layout = FakeLayout(seq, [(0, seq, "video")], pos, f_w)
for s in range(1, f_w):
    perm = build_loopy_perm(layout.segments, layout.position_ids, f_w, s, seq)
    rolled_t = pos[perm][:, 0]
    expect = torch.stack([t_vals[(j + s) % f_w].expand(R) for j in range(f_w)]).reshape(-1)
    check(f"wan-equivalent roll s={s}", torch.equal(rolled_t, expect))
    d_roll = (rolled_t[(f_w - 1) * R] - rolled_t[0]).item()
    check(f"boundary pair adjacent s={s}", abs(abs(d_roll) - 1.0) < 1e-9)

# 4. real H3 PackedLayout: video / cond / text / audio behaviour
from comfy.ldm.minimax.model import PackedLayout, rope_rotation_table

text_len, lt, lh, lw, at = 300, 37, 48, 84, 207
kf1 = {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, lh, lw)}
kf2 = {"resolved_frame_index": 123, "latent": torch.zeros(1, 24, 1, lh, lw)}
layout = PackedLayout(text_len, lt, lh, lw, at, keyframes=[kf1, kf2], refs=None)

segs = {k: [(a, b) for a, b, kk in layout.segments if kk == k]
        for k in ("text", "cond", "audio", "video")}
(va, vb) = segs["video"][0]
frame_rows = (vb - va) // lt
check("layout rows = seq_len", layout.seq_len == layout.position_ids.shape[0])
check("cond segment count = 2 keyframes", len(segs["cond"]) == 2)

s = 5
perm = build_loopy_perm(layout.segments, layout.position_ids, lt, s, layout.seq_len)

jr = torch.arange(lt * frame_rows)
j, r = jr // frame_rows, jr % frame_rows
check("video roll mapping exact", torch.equal(perm[va + jr], va + ((j + s) % lt) * frame_rows + r))

T = layout.position_ids[va: va + lt * frame_rows:frame_rows, 0]
rolled_T = layout.position_ids[perm[va: va + lt * frame_rows:frame_rows], 0]
check("video t-grid rolled by slots", torch.allclose(rolled_T, T[(torch.arange(lt) + s) % lt]))
check("rolled t multiset preserved", torch.equal(rolled_T.sort().values, T.sort().values))

(c1a, c1b), (c2a, c2b) = segs["cond"]
c1_rows = torch.arange(c1a, c1b)
check("first keyframe rolls to slot 5",
      torch.allclose(layout.position_ids[perm[c1_rows], 0], T[5].expand(c1_rows.numel())))
c2_rows = torch.arange(c2a, c2b)
check("last keyframe (slot 36) rolls to slot 4",
      torch.allclose(layout.position_ids[perm[c2_rows], 0], T[4].expand(c2_rows.numel())))
check("cond spatial grid unchanged",
      torch.equal(layout.position_ids[perm[c1_rows], 1:], layout.position_ids[c1_rows, 1:]))

tgts = torch.cat([perm[va + jr], perm[c1_rows], perm[c2_rows]])
check("all rolled rows gather from video segment", bool(((tgts >= va) & (tgts < vb)).all()))

ident = torch.arange(layout.seq_len)
mask_text = torch.zeros(layout.seq_len, dtype=torch.bool)
mask_text[:text_len] = True
check("text rows identity", torch.equal(perm[mask_text], ident[mask_text]))
aa, ab = segs["audio"][0]
mask_audio = torch.zeros(layout.seq_len, dtype=torch.bool)
mask_audio[aa:ab] = True
check("audio rows identity (default)", torch.equal(perm[mask_audio], ident[mask_audio]))

check("shift cycle within 1..f-1",
      all(1 <= shift_of_block(i, 0, lt, 0) <= lt - 1 for i in range(1, 50)))
check("distinct shifts cover cycle",
      sorted(set(shift_of_block(i, 0, lt, 0) for i in range(1, 50)))
      == list(range(1, min(49, lt - 1) + 1)))

# 5. paper Grouped Shifting (Eqs. 10-13): alpha-balanced contiguous groups
alpha_prof = [3.0 * math.exp(-0.25 * i) + 0.05 for i in range(50)]
nb, Tn = 50, 37
sched = build_grouped_schedule(alpha_prof, nb, Tn, -1)
check("grouped anchor argmax excluded", 0 not in sched)
check("grouped covers all rolling blocks", sorted(sched) == list(range(1, 50)))
check("grouped uses all shifts 1..T-1", sorted(set(sched.values())) == list(range(1, Tn)))
order = [sched[i] for i in sorted(sched)]
check("grouped shifts monotone unit steps", all(b - a in (0, 1) for a, b in zip(order, order[1:])))
cnt = Counter(sched.values())
check("dominant layers get solo seams", all(cnt[sched[i]] == 1 for i in (1, 2)))

flat = [1.0] * 50
sched_flat = build_grouped_schedule(flat, 50, 37, -1)
sums = Counter()
for i, sv in sched_flat.items():
    sums[sv] += flat[i]
vals = [sums[k] for k in set(sched_flat.values())]
check("flat profile balances groups (max/min == 2.0)", max(vals) / min(vals) == 2.0)

alpha_mid = [0.1] * 50
alpha_mid[17] = 5.0
sched_mid = build_grouped_schedule(alpha_mid, 50, 21, -1)
check("mid anchor excluded", 17 not in sched_mid)
check("first rolling layer starts at shift 1", sched_mid[0] == 1)

csv = parse_alphas("1.5, 2.5, 0.5", 50)
check("parse CSV", csv[:3] == [1.5, 2.5, 0.5] and len(csv) == 50 and csv[10] == 0.0)
with __import__("tempfile").NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
    json.dump({"alphas": [float(i) for i in range(50)], "anchor": 49}, tf)
    tmp_json = tf.name
check("parse JSON path", parse_alphas(tmp_json, 50)[49] == 49.0)
check("parse empty -> None", parse_alphas("", 50) is None)
check("parse bad path -> None", parse_alphas("/nonexistent/x.json", 50) is None)

# 6. rotation-table shortcut: rolled table == table gathered by perm
inv_freq = torch.rand(16) * 0.05
posf = layout.position_ids.to(torch.float32)
per_axis = posf.unsqueeze(-1) * inv_freq.view(1, 1, -1)
half = torch.cat(per_axis.unbind(dim=1), dim=-1)
angles = torch.cat((half, half), dim=-1)
base_table = rope_rotation_table(angles, torch.float32)
check("index_select table == rebuilt table",
      torch.equal(torch.index_select(base_table, 1, perm),
                  rope_rotation_table(angles[perm], torch.float32)))

from loopy_h3_nodes import _audio_shift_for
check("audio shift of slot 1 = round(5/3) = 2 ticks", _audio_shift_for(1, lt, at) == 2)
check("audio shift of slot 2 = round(25/3) = 8 ticks", _audio_shift_for(2, lt, at) == 8)

# 7. quantile typical matches np.median semantics (torch.median would not)
import numpy as np
steps_even = torch.rand(98)  # even length: torch.median != np.median
check("quantile(0.5) == np.median on even input",
      abs(float(torch.quantile(steps_even, 0.5)) - float(np.median(steps_even.numpy()))) < 1e-6)

# 8. Analyze node internals: markdown, ratio jump
from loopy_h3_nodes import MiniMaxH3LoopTrimAnalyze, MiniMaxH3LoopTrimApply

n = 100
t = torch.linspace(0, 1, n).view(-1, 1, 1, 1)
speed = 1.0 + 3.0 * t
phase = torch.cumsum(speed.flatten() * 0.15, 0).view(-1, 1, 1, 1)
img = (0.5 + 0.45 * torch.sin(phase * 6.283)).expand(n, 48, 64, 3).contiguous()
img[95:] = img[94]
img[-1] = img[0]

cuts = list(range(0, 21))
rows, jump, best = _analyze_cuts(img, cuts)
lo = next(r for r in rows if r["cut"] == jump)
hi = next(r for r in rows if r["cut"] == jump + 1)
check("jump pair straddles the rise", hi["ratio"] > lo["ratio"])
check("best is the smaller-dev side of the jump pair",
      best in (lo["cut"], hi["cut"])
      and next(r for r in rows if r["cut"] == best)["dev"]
      <= min(lo["dev"], hi["dev"]) + 1e-9)
md = _markdown_table(rows, jump, best)
check("markdown has table + best + jump",
      "| cut |" in md and "★ best" in md and "ratio jump" in md)

# 9. Analyze/Apply nodes end to end (stub VIDEO)
from comfy_api.latest import Types


class StubVideo:
    def __init__(self, images, audio=None):
        self.components = Types.VideoComponents(
            images=images, audio=audio, frame_rate=Fraction(24))

    def get_components(self):
        return self.components


a = MiniMaxH3LoopTrimAnalyze()
md, jump2, best2 = a.execute(StubVideo(img), 0, 20, 0.5)
check("analyze node ints match function", best2 == best and jump2 == jump)
md2, j3, b3 = a.execute(StubVideo(img), 0, 20, 1.0)
check("downscale invariance", b3 == best and j3 == jump)

b = MiniMaxH3LoopTrimApply()
audio = {"waveform": torch.randn(1, 2, 48000 * 6), "sample_rate": 48000}
vid = StubVideo(img, audio)

outs = b.execute(vid, 2, 0, 8, False)[0]
check("apply single returns one video", isinstance(outs, list) and len(outs) == 1)
comp = outs[0].get_components()
check("apply single cuts 2 frames", comp.images.shape[0] == 98)
check("apply single trims audio in sync",
      abs(comp.audio["waveform"].shape[-1] / 48000 - 98 / 24) < 0.01)

outs = b.execute(vid, 0, 1, 3, True)[0]
check("apply batch covers range",
      [o.get_components().images.shape[0] for o in outs] == [99, 98, 97])

outs = b.execute(vid, 0, 0, 0, False)[0]
check("apply c=0 passthrough keeps audio",
      outs[0].get_components().audio["waveform"].shape[-1] == 48000 * 6)

check("apply preserves dtype",
      b.execute(StubVideo(img.half()), 1, 0, 0, False)[0][0]
      .get_components().images.dtype == torch.float16)


print("\n%d/%d checks passed" % (sum(1 for _, ok in PASS if ok), len(PASS)))
