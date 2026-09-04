#!/usr/bin/env python3
"""Seamless-loop export & seam quality report for Loopy-H3 wallpapers. CPU only.

ComfyUI's CreateVideo writes the full clip. Because the first and last
keyframes are the same image, the last decoded frame duplicates the first one:
on looped playback you would see it twice. This tool

  1. decodes the clip via ffmpeg (raw rgb24),
  2. measures the loop seam against typical inter-frame motion,
  3. drops the duplicated tail frame (--no-trim to skip; use it when the
     MiniMaxH3LoopTailTrim node already ran inside ComfyUI - double auto-trim
     would cut a second frame),
  4. optionally trims a few more frames to the best-scoring loop point or
     applies a short crossfade,
  5. re-encodes a loop-ready mp4 (yuv420p, +faststart, no audio by default).

Compare mode (--compare 0,1,2,3) cuts each requested amount from the tail,
prints a seam-quality table, localizes the largest ratio jump (empirically the
good cuts straddle it: the low plateau before it is the near-static fl2va
tail) and writes one mp4 per cut (--report-only skips encoding).

Usage:
  python3 scripts/loop_export.py INPUT.mp4 [-o OUT.mp4] [--keep-audio]
       [--trim-search N] [--crossfade F] [--fps 24] [--report-only] [--json]
       [--no-trim] [--compare 0,1,2,3]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np


def probe_frames(path):
    """Frame count + (w, h) via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-count_packets", "-show_entries",
         "stream=nb_read_packets,width,height,r_frame_rate,pix_fmt",
         "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    st = json.loads(out)["streams"][0]
    n = int(st.get("nb_read_packets") or 0)
    if n == 0:  # fall back to duration * fps
        dur = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, check=True).stdout.strip()
        num, den = st["r_frame_rate"].split("/")
        n = int(round(float(dur) * int(num) / int(den)))
    return n, int(st["width"]), int(st["height"])


def decode(path, n, wh):
    w, h = wh
    with tempfile.TemporaryFile() as tmp:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"], stdout=tmp, check=True)
        tmp.seek(0)
        buf = tmp.read()
    frames = np.frombuffer(buf, dtype=np.uint8)
    got = frames.size // (h * w * 3)
    return frames[: got * h * w * 3].reshape(got, h, w, 3).astype(np.float32)


def seam_stats(frames):
    """Loop seam score: boundary = last kept frame -> first frame.

    Returns dict with seam/typical (median) L2 distances normalized per pixel
    and the ratio (1.0 = seam looks like ordinary motion).
    """
    if len(frames) < 3:
        return None
    a = frames[:-1].reshape(len(frames) - 1, -1)
    b = frames[1:].reshape(len(frames) - 1, -1)
    steps = np.linalg.norm(b - a, axis=1) / np.sqrt(a.shape[1])
    seam = np.linalg.norm(frames[-1].reshape(-1) - frames[0].reshape(-1)) / np.sqrt(frames[0].size)
    typ = float(np.median(steps))
    return {"frames": len(frames), "seam": float(seam), "typical": typ,
            "ratio": float(seam / typ) if typ > 1e-6 else float("inf"),
            "max_step": float(steps.max())}


def encode(frames, path, fps, audio_src=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = frames.shape[1:3]
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-"]
    if audio_src:
        cmd += ["-i", audio_src, "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    subprocess.run(cmd, input=frames.astype(np.uint8).tobytes(), check=True)


def crossfade(frames, fade):
    """Blend the last `fade` frames toward the first frame (weights up to 50%,
    so the boundary frame is a midpoint, never a soft duplicate)."""
    if fade <= 0 or len(frames) <= fade:
        return frames
    out = frames.copy()
    ramp = 0.5 * np.arange(1, fade + 1, dtype=np.float32) / fade
    out[-fade:] = (1 - ramp[:, None, None, None]) * frames[-fade:] + \
                  ramp[:, None, None, None] * frames[0]
    return out


def verdict_of(ratio):
    if ratio < 0.6:
        return "duplicate-ish tail"
    return "seamless" if ratio < 1.6 else ("good" if ratio < 2.5 else "visible seam")


def _dev(st):
    """|ratio-1|: the boundary should look like ordinary motion; ratio~0 is a
    soft-duplicate tail (stutter), huge is a hard seam - both are bad."""
    d = abs(st["ratio"] - 1.0)
    if st["ratio"] < 0.25:
        d += 5.0  # frozen near-duplicate tail: guaranteed stutter
    return d


def run_compare(frames, cuts, out_prefix, fps, fade, audio_src, encode_cuts=True):
    """Per-cut seam table, ratio-jump localization, one mp4 per cut.

    Empirical rule (validated on real Loopy-H3 clips): the good cuts cluster
    right at the largest ratio JUMP between consecutive cut counts - the low
    plateau before it is the near-static fl2va tail, the rise past it means
    the boundary entered the moving region. The recommendation picks the
    smaller-dev side of the jump pair; without a pronounced jump (>= 0.1) it
    falls back to the global dev minimum.
    """
    cuts = sorted(set(cuts))
    stats, kept_list = [], []
    for c in cuts:
        kept = frames[: len(frames) - c] if c else frames
        st = {"cut": c, **seam_stats(kept)}
        st["verdict"] = verdict_of(st["ratio"])
        st["dev"] = _dev(st)
        stats.append(st)
        kept_list.append(kept)

    # largest consecutive ratio jump over the enumerated cuts
    jump = None
    for i in range(len(stats) - 1):
        d = stats[i + 1]["ratio"] - stats[i]["ratio"]
        if jump is None or d > jump[0]:
            jump = (d, i)

    if jump is not None and jump[0] >= 0.1:
        lo, hi = stats[jump[1]], stats[jump[1] + 1]
        best = min((lo, hi), key=_dev)
        jump_pair = {lo["cut"], hi["cut"]}
        jump_line = (f"ratio jump: cut {lo['cut']} -> {hi['cut']} "
                     f"({lo['ratio']:.2f} -> {hi['ratio']:.2f}); candidates are these two")
    else:
        best = min(stats, key=_dev)
        jump_pair = set()
        jump_line = "no pronounced ratio jump; ranking by dev"

    print(f"{'cut':>4} {'frames':>6} {'seam':>8} {'typical':>8} {'ratio':>6} {'dev':>5}  verdict")
    for st in stats:
        mark = "  <- jump" if st["cut"] in jump_pair else ""
        print(f"{st['cut']:>4} {st['frames']:>6} {st['seam']:>8.4f} {st['typical']:>8.4f} "
              f"{st['ratio']:>6.2f} {st['dev']:>5.2f}  {st['verdict']}{mark}")
    print(jump_line)
    print(f"best cut: {best['cut']} (dev {best['dev']:.2f}, ratio {best['ratio']:.2f})")

    if encode_cuts:
        for c, kept in zip(cuts, kept_list):
            out = f"{out_prefix}_cut{c}.mp4"
            encode(crossfade(kept, fade), out, fps, audio_src)
            print(f"wrote {out}", file=sys.stderr)
    for st in stats:
        st.pop("max_step", None)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--keep-audio", action="store_true")
    ap.add_argument("--no-trim", action="store_true",
                    help="skip the duplicate-tail auto drop (video already trimmed in-workflow)")
    ap.add_argument("--trim-search", type=int, default=0, metavar="N",
                    help="also try trimming up to N extra tail frames, keep the best seam")
    ap.add_argument("--crossfade", type=int, default=0, metavar="F",
                    help="blend F tail frames toward the first frame (max weight 50%)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--compare", default=None, metavar="CUTS",
                    help="e.g. 0,1,2,3: cut each amount, print the seam table with the "
                         "ratio-jump localization and write one mp4 per cut "
                         "(combine with --report-only to only see the numbers)")
    args = ap.parse_args()

    n, w, h = probe_frames(args.input)
    frames = decode(args.input, n, (w, h))
    print(f"decoded {len(frames)} frames {h}x{w}", file=sys.stderr)
    out_prefix = args.output or args.input.rsplit(".", 1)[0]

    if args.compare:
        cuts = [int(c) for c in str(args.compare).split(",") if str(c).strip() != ""]
        stats = run_compare(frames, cuts, out_prefix, args.fps, args.crossfade,
                            args.input if args.keep_audio else None,
                            encode_cuts=not args.report_only)
        if args.json:
            print(json.dumps(stats, indent=1))
        return

    # H3 fl2va loop: first and last keyframes are the same image -> decoded
    # tail frame duplicates the head frame; detect via the median step.
    steps = np.linalg.norm((frames[1:] - frames[:-1]).reshape(len(frames) - 1, -1), axis=1) \
        / np.sqrt(frames[0].size)
    typical = float(np.median(steps))
    dup = np.linalg.norm(frames[-1] - frames[0]) / np.sqrt(frames[0].size)
    drop_last = (not args.no_trim) and dup < max(typical * 2.0, 1e-4)
    kept = frames[:-1] if drop_last else frames
    report = {"decoded": len(frames), "duplicate_tail_dropped": bool(drop_last),
              "tail_head_dist": float(dup), "tail_head_over_typical": float(dup / typical)
              if typical > 1e-6 else None}

    base = seam_stats(kept)
    base["dev"] = _dev(base)
    best_cut, best = 0, base
    for cut in range(1, min(args.trim_search, max(0, len(kept) - 8)) + 1):
        st = seam_stats(kept[:-cut]) if cut else base
        if st:
            st["dev"] = _dev(st)
            if st["dev"] < best["dev"]:
                best_cut, best = cut, st
    if best_cut:
        kept = kept[:-best_cut]
    report["trim_extra_frames"] = best_cut
    report["loop"] = best

    if args.json:
        print(json.dumps(report, indent=1))
    else:
        r = best["ratio"]
        print(f"loop frames: {best['frames']}  seam {best['seam']:.4f}  "
              f"typical {best['typical']:.4f}  ratio {r:.2f}  -> {verdict_of(r)}")

    if args.report_only:
        return
    out = out_prefix + "_loop.mp4"
    kept = crossfade(kept, args.crossfade)
    encode(kept, out, args.fps, args.input if args.keep_audio else None)
    print(f"wrote {out} ({len(kept)} frames)", file=sys.stderr)


if __name__ == "__main__":
    main()
