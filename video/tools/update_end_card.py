"""Replace the 'target' numbers in the LABEEB demo film with the real results.

Two edits, frame by frame:
  A. 63-67 s: caption 'TARGET: >= 30% LESS INFERENCE TIME THAN ALWAYS USING M1'
  B. 83 s-end: the four pills and the 'Research targets' line on the end card
For each frame, the background inside the old text strip is rebuilt from the frame's own pixels
just above and below it (vertical interpolation), so fades and moving glows are followed. How visible
the old text is in that frame is measured and the new text is shown at the same visibility.
Usage: python fix_video.py IN.mp4 OUT_1080.mp4
"""
import subprocess, sys
import numpy as np
import cairocffi as cairo

SRC, DST = sys.argv[1], sys.argv[2]
W, H, FPS = 1920, 1080, 30

PILLS = ["15.8× smaller model", "47% less CPU time than M1", "Error within 4.4% of M1",
         "Uncertainty-guided routing"]
FOOT = "Validation results · NREL reverse-osmosis experiments · 3 seeds"
TARGET = "RESULT: 47% LESS INFERENCE TIME THAN ALWAYS USING M1"


def layer(w, h, draw):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    draw(ctx)
    a = np.frombuffer(surf.get_data(), np.uint8).reshape(h, w, 4).astype(np.float32) / 255.0
    rgb = a[..., [2, 1, 0]]          # premultiplied BGRA -> RGB (premultiplied)
    return rgb, a[..., 3:4]


def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -np.pi / 2, 0); ctx.arc(x + w - r, y + h - r, r, 0, np.pi / 2)
    ctx.arc(x + r, y + h - r, r, np.pi / 2, np.pi); ctx.arc(x + r, y + r, r, np.pi, 1.5 * np.pi)
    ctx.close_path()


def text_c(ctx, s, cx, cy, size, rgb, weight=cairo.FONT_WEIGHT_NORMAL, track=0.0):
    ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, weight); ctx.set_font_size(size)
    ctx.set_source_rgb(*[c / 255 for c in rgb])
    widths = [ctx.text_extents(ch)[4] for ch in s]
    total = sum(widths) + track * size * (len(s) - 1)
    asc = ctx.font_extents()[0]; x = cx - total / 2; y = cy + asc * 0.36
    for ch, adv in zip(s, widths):
        ctx.move_to(x, y); ctx.show_text(ch); x += adv + track * size


# ---- end card (strip y 486..652, x 150..1770) ----
EY0, EY1, EX0, EX1 = 486, 652, 150, 1770


def draw_pill(i):
    def d(ctx):
        x, y, w, h = 170 + 400 * i - EX0, 500 - EY0, 380, 70
        rrect(ctx, x, y, w, h, 35); ctx.set_source_rgba(0.55, 0.85, 1.0, 0.05); ctx.fill_preserve()
        ctx.set_source_rgba(110 / 255, 175 / 255, 200 / 255, 0.75); ctx.set_line_width(2); ctx.stroke()
        text_c(ctx, PILLS[i], x + w / 2, y + h / 2, 23.5, (212, 234, 250))
    return layer(EX1 - EX0, EY1 - EY0, d)


def draw_foot(ctx):
    text_c(ctx, FOOT, 960 - EX0, 622 - EY0, 20.5, (162, 197, 222))


PILL_L = [draw_pill(i) for i in range(4)]
FOOT_L = layer(EX1 - EX0, EY1 - EY0, draw_foot)
REG = [(500, 570, 170 + 400 * i, 550 + 400 * i) for i in range(4)] + [(606, 640, 620, 1300)]

# ---- caption prefix only: 'TARGET: >= 30%' (x 382..576) -> 'RESULT: 47%', rest of caption untouched ----
PX0, PX1, PY0, PY1 = 372, 585, 852, 892


def draw_prefix(ctx, size=21.0, end_x=576 - PX0, base_y=880 - PY0):
    """'RESULT: 47%' in the film's own lettering (fitted on 'TARGET:'): Inter Regular 21.5 px,
    tracking chosen so that 'TARGET:' spans 105 px of ink, words 14 px apart, ink ends at x = 576."""
    ctx.select_font_face("Inter SemiBold", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); ctx.set_font_size(size)
    ext = lambda w: [ctx.text_extents(ch) for ch in w]
    def span(w, tr):
        e = ext(w)
        return sum(x[4] for x in e[:-1]) + tr * (len(w) - 1) + e[-1][0] + e[-1][2] - e[0][0]
    t0 = ext("TARGET:"); tr = (105 - span("TARGET:", 0)) / 6
    words = ["RESULT:", "47%"]; gap = 14
    total = sum(span(w, tr) for w in words) + gap * (len(words) - 1)
    x_ink = end_x - total
    ctx.set_source_rgb(196 / 255, 220 / 255, 234 / 255)
    for w in words:
        e = ext(w); x = x_ink - e[0][0]
        for ch, ee in zip(w, e):
            ctx.move_to(x, base_y); ctx.show_text(ch); x += ee[4] + tr
        x_ink += span(w, tr) + gap


PREFIX_L = layer(PX1 - PX0, PY1 - PY0, draw_prefix)

# ---- caption (strip y 848..898, x 360..1240) ----
TY0, TY1, TX0, TX1 = 848, 898, 360, 1240
TARGET_L = layer(TX1 - TX0, TY1 - TY0,
                 lambda ctx: text_c(ctx, TARGET, 795 - TX0, 873 - TY0, 21, (214, 240, 252),
                                    cairo.FONT_WEIGHT_BOLD, track=0.13))
TREG = (856, 890, 378, 1214)


def inpaint(strip):
    """Rebuild a strip by interpolating, column by column, between its top and bottom rows."""
    top = strip[:3].mean(0); bot = strip[-3:].mean(0)
    t = np.linspace(0, 1, strip.shape[0])[:, None, None]
    return top[None] * (1 - t) + bot[None] * t


def feather(h, w, f=6):
    m = np.ones((h, w), np.float32)
    for k in range(f):
        v = (k + 1) / (f + 1)
        m[k, :] = np.minimum(m[k, :], v); m[-k - 1, :] = np.minimum(m[-k - 1, :], v)
        m[:, k] = np.minimum(m[:, k], v); m[:, -k - 1] = np.minimum(m[:, -k - 1], v)
    return m[..., None]


def visibility(frame, clean, ref_frame, ref_clean, y0, y1, x0, x1, oy, ox):
    a = np.abs(frame[y0:y1, x0:x1] - clean[y0 - oy:y1 - oy, x0 - ox:x1 - ox]).mean()
    b = np.abs(ref_frame[y0:y1, x0:x1] - ref_clean[y0 - oy:y1 - oy, x0 - ox:x1 - ox]).mean()
    return float(np.clip((a - 1.0) / max(b - 1.0, 1e-6), 0, 1))


def grab(t):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", SRC, "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32)


REF_END = grab(87.0); REF_END_C = inpaint(REF_END[EY0:EY1, EX0:EX1])
REF_T = grab(64.5); REF_T_C = inpaint(REF_T[TY0:TY1, TX0:TX1])
CLEAN_T = grab(63.0)[TY0:TY1, TX0:TX1]                       # same scene, caption not shown yet
OLD_DELTA = REF_T[TY0:TY1, TX0:TX1] - CLEAN_T                # the old caption on its own
NEW_DELTA = None                                             # set below
A_REF = grab(66.0); B_REF = grab(67.6)                       # crossfade: scene A (with caption) -> scene B
XR = (205, 245, 470, 1120)                                   # region with content in A only
def crossfade_w(fr):
    y0, y1, x0, x1 = XR
    a = np.abs(fr[y0:y1, x0:x1] - B_REF[y0:y1, x0:x1]).mean()
    b = np.abs(A_REF[y0:y1, x0:x1] - B_REF[y0:y1, x0:x1]).mean()
    return float(np.clip(a / b, 0, 1))


A_S = A_REF[TY0:TY1, TX0:TX1]; B_S = B_REF[TY0:TY1, TX0:TX1]
D_AB = A_S - B_S; N_AB = (D_AB ** 2).sum(-1)


def box(x, k=5):
    p = k // 2; xp = np.pad(x, p, mode="edge"); out = np.zeros_like(x)
    for dy in range(k):
        for dx in range(k):
            out += xp[dy:dy + x.shape[0], dx:dx + x.shape[1]]
    return out / (k * k)


def pixel_w(strip):
    """Per pixel: how much of scene A (with the caption) still shows during the transition."""
    w = ((strip - B_S) * D_AB).sum(-1) / np.maximum(N_AB, 1.0)
    valid = N_AB > 300
    fill = np.median(w[valid]) if valid.any() else 0.0
    w = np.where(valid, w, fill)
    return np.clip(box(np.clip(w, 0, 1)), 0, 1)[..., None]


MASK_E = feather(EY1 - EY0, EX1 - EX0); MASK_T = feather(TY1 - TY0, TX1 - TX0)


def composite(clean, layers_alphas):
    out = clean.copy()
    for (rgb, a), vis in layers_alphas:
        if vis <= 0:
            continue
        a2 = a * vis
        out = out * (1 - a2) + rgb * 255.0 * vis
    return out


CLEAN_P = grab(63.0)[PY0:PY1, PX0:PX1]
OLD_P = REF_T[PY0:PY1, PX0:PX1] - CLEAN_P
rgb_p, a_p = PREFIX_L
SWAP_P = ((CLEAN_P * (1 - a_p) + rgb_p * 255.0) - CLEAN_P) - OLD_P
B_P = B_REF[PY0:PY1, PX0:PX1]
TXT = (OLD_P.mean(-1) > 60) & (B_P.mean(-1) < 70)      # letter pixels on the dark part of the card
SEE_THROUGH = np.clip((90 - B_P.mean(-1, keepdims=True)) / 30, 0, 1)   # 1 on the dark card, 0 on the bright bar
CARD = (858, 888, 222, 330)          # 'CAPACITY' label of the next scene's card


def card_on(fr):
    y0, y1, x0, x1 = CARD
    return np.abs(fr[y0:y1, x0:x1] - B_REF[y0:y1, x0:x1]).mean() < 15

dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", SRC, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                        "-r", str(FPS), "-i", "-", "-i", SRC, "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy",
                        "-movflags", "+faststart", "-shortest", DST], stdin=subprocess.PIPE)
n = 0; log = []
while True:
    buf = dec.stdout.read(W * H * 3)
    if len(buf) < W * H * 3:
        break
    t = n / FPS
    if 62.5 <= t <= 67.5 or t >= 82.8:
        fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.float32)
        if t < 70:
            if not card_on(fr):
                clean = inpaint(fr[TY0:TY1, TX0:TX1])
                v = visibility(fr, clean, REF_T, REF_T_C, *TREG, TY0, TX0)
            else:                                     # next scene's card covers the prefix: measure what shows through
                r = (fr[PY0:PY1, PX0:PX1] - B_P)[TXT]
                o = OLD_P[TXT]
                v = float(np.clip((r * o).sum() / (o * o).sum(), 0, 1))
                fr[PY0:PY1, PX0:PX1] += v * SWAP_P * SEE_THROUGH
                log.append((round(t, 2), "T", round(v, 2))); enc.stdin.write(np.clip(fr, 0, 255).astype(np.uint8).tobytes()); n += 1
                continue
            fr[PY0:PY1, PX0:PX1] += v * SWAP_P
            log.append((round(t, 2), "T", round(v, 2)))
        else:
            clean = inpaint(fr[EY0:EY1, EX0:EX1])
            vis = [visibility(fr, clean, REF_END, REF_END_C, *r, EY0, EX0) for r in REG]
            base = [0.012, 0.015, 0.05, 0.12, 0.015]                            # glow-only readings before the pills appear
            vis = [float(np.clip((v - b) / (1 - b), 0, 1)) for v, b in zip(vis, base)]
            k = float(np.clip(max(vis) * 100, 0, 1))                           # remove the old pills as soon as any shows
            if k > 0:
                new = composite(clean, list(zip(PILL_L + [FOOT_L], vis)))
                m = MASK_E * k
                fr[EY0:EY1, EX0:EX1] = fr[EY0:EY1, EX0:EX1] * (1 - m) + new * m
            log.append((round(t, 2), "E", [round(v, 2) for v in vis]))
        buf = np.clip(fr, 0, 255).astype(np.uint8).tobytes()
    enc.stdin.write(buf); n += 1
enc.stdin.close(); enc.wait(); dec.wait()
print("frames", n)
for row in log[::6]:
    print(row)
