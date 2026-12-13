#!/usr/bin/env python3
"""
lighthouse.py — the reference photograph, gently brought to life.

v2, restructured for visual quality. What was wrong with v1:
  * a 300x200 grid punched through a high-contrast circular dot mask,
    leaving near-black gaps between dots (the screen-door / halftone look);
  * +28% saturation, added grain and bloom on top of flat procedural shapes,
    so the scene looked artificial no matter how the dots were tuned.

How v2 works instead:
  * The original photo (reference.jpg, kept beside this script) is the base,
    so the lighthouse, house, sailboat, clouds and sunset palette are
    preserved exactly — nothing is redrawn or redesigned.
  * Each region is animated with a soft, periodic displacement field:
    clouds drift, the sea ripples, reflections shimmer, vegetation sways.
    The sailboat is lifted out as a sprite (the sea behind it is filled in)
    so it can sail fully from left to right across the sea, bobbing,
    pitching and breathing in the breeze, passing behind the lighthouse
    and house and out of the right edge before re-entering from the left.
    Its golden reflection and a soft wake travel with it.
  * One directed timeline per loop: sunset hold (boat absent), gradual
    transition to night, night hold, only then the boat's full journey
    under constant moonlight, a peaceful night ending, and a gentle dawn
    return. Deep navy sky, glowing moon with a silver path on the water,
    soft stars, moonlit clouds, realistic warm house windows, and a
    golden rotating lighthouse beam that sweeps sky and ocean.
  * The pixel aesthetic is a soft blend: the finished frame is downscaled
    with a high-quality filter, smoothly upscaled back, and mixed with the
    smooth frame. No dots, no grid, no black outlines, no flicker — pixels
    you feel rather than see. Tune with --pixel-cell / --pixel-strength.
  * Every motion is an integer number of cycles per loop, so the animation
    loops seamlessly with no jumps.

Run it:
    python lighthouse.py                       # live window
    python lighthouse.py --mp4 out.mp4         # 1920px, 24 fps, 44 s loop
    python lighthouse.py --gif out.gif
    python lighthouse.py --png out.png --time 3
    python lighthouse.py --width 1920 --height 1080 --mp4 out.mp4
                                               # 16:9 crop (default keeps
                                               # the photo's own aspect)

Needs: numpy, Pillow   (pip install numpy pillow)
       ffmpeg only for --mp4 export.
"""

import argparse
import io
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

LOOP = 44.0               # seconds per seamless cinematic loop
# Master timeline (seconds). The boat only moves in Phase 4, after the
# day-to-night transition has fully finished; lighting is then constant.
DAY_END = 2.5             # Phase 1: sunset hold, boat off-screen left
DUSK_END = 8.0            # Phase 2: gradual transition to night
BOAT_START = 10.5         # Phase 3: night hold, then Phase 4 begins
BOAT_END = 36.5           # Phase 4: full left-to-right journey (26 s)
NIGHT_END = 39.5          # Phase 5: peaceful night ending
# 39.5 -> LOOP: gentle dawn return, boat absent, so the loop is seamless
WORK_W = 1024             # internal animation width (photo is upscaled to it)
HORIZON = 0.565           # horizon line in the photo, fraction of height
LAMP = (0.565, 0.272)     # lantern centre, fraction of width/height
MOON = (0.385, 0.135)     # moon centre, away from the lighthouse


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bilinear(img, sx, sy):
    """Sample img (H, W, C) at float coordinates sx, sy. Edge-clamped."""
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(sx).astype(np.int32), 0, w - 2)
    y0 = np.clip(np.floor(sy).astype(np.int32), 0, h - 2)
    fx = np.clip(sx - x0, 0.0, 1.0)[..., None]
    fy = np.clip(sy - y0, 0.0, 1.0)[..., None]
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bot = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bot * fy


def polygon_mask(size, polygons, feather=3.0):
    """Soft 0..1 mask from fractional polygons, feathered edges."""
    w, h = size
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for poly in polygons:
        d.polygon([(x * w, y * h) for x, y in poly], fill=255)
    if feather:
        m = m.filter(ImageFilter.GaussianBlur(feather))
    return np.asarray(m, dtype=np.float32) / 255.0


def night_grade(arr, sky, sea, yf):
    """Sunset photo -> moonlit night, preserving shapes and cloud detail.

    Sky and sea get their own deep-blue palettes driven by the photo's
    luminance (so clouds and waves keep their modelling); land and
    buildings are darkened and cooled. Nothing is redrawn.
    """
    lum = (arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152
           + arr[..., 2] * 0.0722)
    desat = arr * 0.5 + lum[..., None] * 0.5
    curved = 255.0 * np.clip(desat / 255.0, 0, 1) ** 1.3
    night = curved * np.array([0.42, 0.58, 0.92], dtype=np.float32) \
        + np.array([4, 8, 22], dtype=np.float32)

    grad = np.clip(yf / HORIZON, 0, 1)[..., None]
    sky_col = (np.array([8, 16, 42], dtype=np.float32) * (1 - grad)
               + np.array([27, 43, 80], dtype=np.float32) * grad
               + (lum / 255.0)[..., None] ** 1.5 * 150.0
               * np.array([0.40, 0.38, 0.60], dtype=np.float32))
    night = night * (1 - sky[..., None] * 0.78) + sky_col * sky[..., None] * 0.78

    sea_col = (np.array([6, 20, 42], dtype=np.float32)
               + (lum / 255.0)[..., None] ** 1.3 * 125.0
               * np.array([0.35, 0.55, 0.85], dtype=np.float32))
    night = night * (1 - sea[..., None] * 0.68) + sea_col * sea[..., None] * 0.68
    return np.clip(night, 0, 255)


def scale_alpha(img, factor):
    """Copy of an RGBA overlay with its alpha multiplied by factor."""
    if factor <= 0.003:
        return None
    if factor >= 0.999:
        return img
    out = img.copy()
    alpha = out.getchannel("A").point(lambda a: int(a * factor))
    out.putalpha(alpha)
    return out


def night_amount(t):
    """0 at sunset, 1 at full night, following the master timeline.

    Smoothstep easing for the dusk; night then stays exactly constant
    through the hold, the whole boat journey and the ending. The dawn
    return at the very end (boat absent) keeps the loop seamless.
    """
    tt = t % LOOP
    dusk = float(smoothstep(DAY_END, DUSK_END, np.float32(tt)))
    dawn = float(smoothstep(NIGHT_END, LOOP, np.float32(tt)))
    return dusk * (1.0 - dawn)


# --------------------------------------------------------------------------
# The scene: photo base, region masks, sailboat sprite
# --------------------------------------------------------------------------
# Sailboat outline traced from the photo (fractions of width/height).
BOAT_POLYGONS = [
    # mainsail, foresail, two jibs
    [(0.198, 0.610), (0.222, 0.645), (0.224, 0.785), (0.165, 0.785),
     (0.172, 0.745), (0.185, 0.685)],
    [(0.238, 0.640), (0.256, 0.662), (0.257, 0.785), (0.230, 0.785)],
    [(0.262, 0.665), (0.286, 0.785), (0.259, 0.785)],
    [(0.268, 0.650), (0.306, 0.776), (0.281, 0.786)],
    # hull and stern flag
    [(0.168, 0.790), (0.292, 0.784), (0.283, 0.807), (0.250, 0.818),
     (0.195, 0.818), (0.174, 0.805)],
    [(0.158, 0.783), (0.173, 0.788), (0.171, 0.802), (0.159, 0.798)],
    # masts (thin rectangles) and the flag at the mainmast head
    [(0.219, 0.574), (0.227, 0.574), (0.227, 0.790), (0.219, 0.790)],
    [(0.254, 0.624), (0.261, 0.624), (0.261, 0.790), (0.254, 0.790)],
    [(0.205, 0.574), (0.224, 0.576), (0.223, 0.588), (0.206, 0.586)],
]

# Buildings that must stay perfectly still while sky and sea move.
STRUCTURE_POLYGONS = [
    # lighthouse tower, gallery and lantern
    [(0.512, 0.800), (0.520, 0.420), (0.512, 0.395), (0.512, 0.355),
     (0.528, 0.345), (0.528, 0.240), (0.545, 0.205), (0.565, 0.185),
     (0.588, 0.205), (0.602, 0.240), (0.602, 0.345), (0.618, 0.355),
     (0.618, 0.395), (0.610, 0.420), (0.612, 0.800)],
    # keeper's house
    [(0.583, 0.900), (0.583, 0.700), (0.615, 0.600), (0.650, 0.565),
     (0.655, 0.558), (0.678, 0.558), (0.682, 0.590), (0.775, 0.588),
     (0.778, 0.555), (0.800, 0.555), (0.804, 0.590), (0.855, 0.595),
     (0.898, 0.790), (0.885, 0.900)],
    # small red-roofed annex
    [(0.443, 0.860), (0.443, 0.770), (0.520, 0.735), (0.590, 0.750),
     (0.590, 0.860)],
]

# The boat's golden reflection in the photo (lifted out and moved with it).
REFLECTION_POLYGONS = [
    [(0.175, 0.810), (0.288, 0.810), (0.276, 0.902), (0.188, 0.908)],
]

# Foreground that must pass in front of the boat: rocks and shore.
FOREGROUND_POLYGONS = [
    [(0.255, 0.930), (0.330, 0.875), (0.420, 0.852), (0.500, 0.885),
     (0.530, 0.930), (0.530, 1.0), (0.255, 1.0)],
    [(0.860, 0.860), (0.930, 0.800), (1.0, 0.790), (1.0, 1.0), (0.860, 1.0)],
]


class Scene:
    def __init__(self, photo_path, work_w=WORK_W):
        photo = Image.open(photo_path).convert("RGB")
        self.aspect = photo.width / photo.height
        w = work_w
        h = int(round(w / self.aspect))
        self.size = (w, h)
        base = photo.resize((w, h), Image.LANCZOS)
        # the gentlest possible grade: a whisper of warmth, nothing else
        arr = np.asarray(base, dtype=np.float32)
        arr *= np.array([1.015, 1.0, 0.99], dtype=np.float32)
        self.photo = np.clip(arr, 0, 255)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.xf, self.yf = xx / w, yy / h
        self.xx, self.yy = xx, yy

        structure = polygon_mask((w, h), STRUCTURE_POLYGONS, feather=4)
        boat = polygon_mask((w, h), BOAT_POLYGONS, feather=2)
        # add the thin rigging lines to the sprite mask, or they would be
        # left behind as ghosts when the boat sails away
        mask_img = Image.fromarray((boat * 255).astype(np.uint8))
        md = ImageDraw.Draw(mask_img)
        for (ax, ay), (bx, by) in [
                ((0.223, 0.578), (0.165, 0.785)),
                ((0.223, 0.578), (0.305, 0.780)),
                ((0.258, 0.628), (0.305, 0.780)),
                ((0.223, 0.610), (0.258, 0.640))]:
            md.line([(ax * w, ay * h), (bx * w, by * h)], fill=255, width=2)
        boat = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(1)),
                          dtype=np.float32) / 255.0
        self.boat_mask = boat

        # --- region masks -------------------------------------------------
        sky = smoothstep(HORIZON + 0.012, HORIZON - 0.03, self.yf)
        self.sky_mask = sky * (1 - structure)

        sea = (smoothstep(HORIZON - 0.004, HORIZON + 0.02, self.yf)
               * smoothstep(0.94, 0.86, self.yf))
        # sea is visible left of the shore and in a strip on the right
        sea *= np.maximum(smoothstep(0.50, 0.43, self.xf),
                          smoothstep(0.86, 0.90, self.xf)
                          * smoothstep(0.80, 0.74, self.yf))
        self.sea_mask = sea * (1 - structure)

        green = ((self.photo[..., 1] > self.photo[..., 0] + 6)
                 & (self.photo[..., 1] > self.photo[..., 2] - 4)).astype(np.float32)
        veg = green * smoothstep(0.74, 0.84, self.yf)
        veg = np.maximum(veg, smoothstep(0.93, 0.98, self.yf))
        self.veg_mask = np.asarray(
            Image.fromarray((veg * 255).astype(np.uint8))
            .filter(ImageFilter.GaussianBlur(3)), dtype=np.float32) / 255.0

        reflection = polygon_mask((w, h), REFLECTION_POLYGONS, feather=8)
        self.night_photo = night_grade(self.photo, self.sky_mask,
                                       self.sea_mask, self.yf)

        # --- bases with the boat filled in (day and night) ----------------
        # Sample the sea from further left (same wave bands, same light)
        # and blend it in where the boat sits, so the sprite can sail away
        # without leaving a hole or a ghost. The fill mask is dilated so
        # rigging lines and sail edges are covered too.
        fill_img = Image.fromarray(
            (np.maximum(boat, reflection) * 255).astype(np.uint8))
        fill_img = fill_img.filter(ImageFilter.MaxFilter(17)) \
            .filter(ImageFilter.GaussianBlur(4))
        fill = (np.asarray(fill_img, dtype=np.float32) / 255.0)[..., None]

        def make_base(photo_arr):
            # horizontal interpolation between the sea either side of the
            # boat, plus fine wave detail borrowed from further left
            x0, x1 = int(w * 0.138), int(w * 0.338)
            t = np.clip((np.arange(w, dtype=np.float32) - x0) / (x1 - x0),
                        0, 1)[None, :, None]
            grad = (photo_arr[:, x0:x0 + 1] * (1 - t)
                    + photo_arr[:, x1:x1 + 1] * t)
            shifted = np.roll(photo_arr, int(w * 0.165), axis=1)
            blurred = np.asarray(
                Image.fromarray(np.clip(shifted, 0, 255).astype(np.uint8))
                .filter(ImageFilter.GaussianBlur(2.5)), dtype=np.float32)
            filled = grad + (shifted - blurred) * 0.65
            base = photo_arr * (1 - fill) + filled * fill
            return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

        self.base_day_img = make_base(self.photo)
        self.base_night_img = make_base(self.night_photo)

        # --- sailboat sprite ----------------------------------------------
        x0, x1 = int(w * 0.145), int(w * 0.325)
        y0, y1 = int(h * 0.555), int(h * 0.835)
        self.boat_box = (x0, y0, x1, y1)
        alpha = boat[y0:y1, x0:x1][..., None] * 255
        day = self.photo[y0:y1, x0:x1]
        # moonlit sails keep a little of their warm sunset light
        lum = (day[..., 0] * 0.2126 + day[..., 1] * 0.7152
               + day[..., 2] * 0.0722)
        moonlit = (255.0 * np.clip((day * 0.65 + lum[..., None] * 0.35)
                                   / 255.0, 0, 1) ** 1.25
                   * np.array([0.60, 0.70, 0.98], dtype=np.float32)
                   + np.array([5, 9, 22], dtype=np.float32))
        night_boat = np.clip(moonlit * 0.58 + day * 0.34, 0, 255)
        self.boat_day = np.dstack([day, alpha]).astype(np.float32)
        self.boat_night = np.dstack([night_boat, alpha]).astype(np.float32)
        # height above the hull, for the breeze warp (0 at hull, 1 at mast)
        sy = np.linspace(0, 1, y1 - y0, dtype=np.float32)[:, None]
        self.sail_lift = np.clip((0.82 - (y0 / h + sy * (y1 - y0) / h)) / 0.24,
                                 0, 1) * np.ones((1, x1 - x0), dtype=np.float32)

        # reflection sprite, pasted under the boat wherever it sails
        rx0, rx1 = int(w * 0.150), int(w * 0.315)
        ry0, ry1 = int(h * 0.800), int(h * 0.920)
        self.refl_box = (rx0, ry0, rx1, ry1)
        ralpha = reflection[ry0:ry1, rx0:rx1][..., None] * 0.88 * 255
        rday = self.photo[ry0:ry1, rx0:rx1]
        rlum = (rday[..., 0] * 0.2126 + rday[..., 1] * 0.7152
                + rday[..., 2] * 0.0722)
        # golden by day, silver-blue by night
        rnight = np.clip(rlum[..., None]
                         * np.array([0.55, 0.70, 1.0], dtype=np.float32)
                         * 0.92, 0, 255)
        self.refl_day = np.dstack([rday, ralpha]).astype(np.float32)
        self.refl_night = np.dstack([rnight, ralpha]).astype(np.float32)

        # foreground layer (buildings, rocks, vegetation) composited over
        # the boat so it passes behind the shore, warped with the same
        # mesh as the base so the sway stays aligned
        fg = np.maximum(structure, self.veg_mask)
        fg = np.maximum(fg, polygon_mask((w, h), FOREGROUND_POLYGONS,
                                         feather=4))
        self.fg_day = Image.fromarray(
            np.dstack([self.photo, fg[..., None] * 255]).astype(np.uint8),
            "RGBA")
        self.fg_night = Image.fromarray(
            np.dstack([self.night_photo,
                       fg[..., None] * 255]).astype(np.uint8), "RGBA")

        self.moon_overlay = self._make_moon()
        self.star_layers = self._make_stars()
        self.windows_overlay = self._make_windows()

        # Coarse warp grid: displacement is evaluated only at grid points
        # and PIL interpolates smoothly inside each cell. This is what makes
        # 24 fps export practical in pure numpy/Pillow, and the motion is
        # slow enough that a 32 px grid is indistinguishable from per-pixel.
        cell = 32
        self.grid_xs = list(range(0, w, cell)) + [w]
        self.grid_ys = list(range(0, h, cell)) + [h]
        gy, gx = np.meshgrid(self.grid_ys, self.grid_xs, indexing="ij")
        self.gx = np.clip(gx, 0, w - 1)
        self.gy = np.clip(gy, 0, h - 1)
        self.gxf = self.gx / w
        self.gyf = self.gy / h
        self.g_sky = self.sky_mask[self.gy, self.gx]
        self.g_sea = self.sea_mask[self.gy, self.gx]
        self.g_veg = self.veg_mask[self.gy, self.gx]
        self.g_depth = np.clip((self.gyf - HORIZON) / 0.35, 0, 1)

    # ----------------------------------------------------------------------
    def _make_moon(self):
        """Luminous moon: shaded disc, soft craters, atmospheric glow."""
        w, h = self.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy, r = MOON[0] * w, MOON[1] * h, 0.033 * w
        dist = np.hypot(xx - cx, yy - cy)
        glow = np.exp(-(dist / (r * 3.4)) ** 2) * 0.42
        glow += np.exp(-(dist / (r * 1.5)) ** 2) * 0.35
        disc = smoothstep(r + 1.5, r - 1.5, dist)
        shade = 242 - 46 * np.clip(dist / r, 0, 1) ** 2
        rng = np.random.default_rng(4)
        craters = np.zeros((h, w), dtype=np.float32)
        for _ in range(26):
            a, d = rng.uniform(0, 6.28), rng.uniform(0, 0.78) * r
            px, py = cx + d * np.cos(a), cy + d * np.sin(a)
            craters += np.exp(-((xx - px) ** 2 + (yy - py) ** 2)
                              / rng.uniform(18, 90)) * rng.uniform(6, 20)
        moon_rgb = np.dstack([shade - craters,
                              shade - 6 - craters,
                              shade - 22 - craters * 0.7])
        rgb = np.where(disc[..., None] > 0.5, moon_rgb,
                       np.array([214, 226, 248], dtype=np.float32))
        alpha = np.clip(glow + disc, 0, 1)
        overlay = np.dstack([rgb, alpha[..., None] * 255])
        return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8),
                               "RGBA")

    def _make_stars(self):
        """Two soft star layers (for gentle twinkle), only in clear sky."""
        w, h = self.size
        rng = np.random.default_rng(12)
        layers = []
        for layer in range(2):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            placed = 0
            while placed < 85:
                x, y = rng.uniform(0, 1), rng.uniform(0.01, 0.52)
                px, py = int(x * w), int(y * h)
                r_, g_, b_ = self.photo[py, px]
                # skip orange cloud tops; stars belong in blue sky
                if b_ < r_ - 25 or np.hypot(x - MOON[0], y - MOON[1]) < 0.07:
                    continue
                rad = rng.uniform(0.7, 1.9)
                a = int(rng.uniform(90, 230))
                d.ellipse([px - rad, py - rad, px + rad, py + rad],
                          fill=(226, 234, 252, a))
                placed += 1
            layers.append(img.filter(ImageFilter.GaussianBlur(0.7)))
        return layers

    def _make_windows(self):
        """Warm interior light in the house's real windows.

        Each pane is inset inside its original frame: amber gradient
        (brighter low, as if lit from inside), curtain-like variation,
        dark mullions and frame edges kept visible, a faint diagonal
        reflection, and only a tight diffusion glow. Some panes stay
        dim or dark, as in a real house at night. Ground-floor panes
        are occluded by the foreground bushes.
        """
        w, h = self.size
        panes = [  # (x, y, width, height, brightness, arched)
            (0.632, 0.700, 0.015, 0.068, 0.50, False),   # left upper, narrow
            (0.654, 0.700, 0.021, 0.068, 0.88, False),   # left upper, main
            (0.718, 0.680, 0.026, 0.060, 0.34, False),   # dormer row
            (0.752, 0.680, 0.013, 0.060, 0.18, False),
            (0.772, 0.680, 0.023, 0.060, 0.52, False),
            (0.802, 0.680, 0.023, 0.060, 0.95, False),   # sunlit in photo
            (0.668, 0.812, 0.026, 0.062, 0.78, True),    # arched ground floor
            (0.718, 0.812, 0.026, 0.062, 0.36, True),
            (0.762, 0.812, 0.026, 0.062, 0.92, True),
            (0.812, 0.812, 0.024, 0.058, 0.46, True),
        ]
        rng = np.random.default_rng(9)
        layer = np.zeros((h, w, 4), dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        for x, y, pw, ph, bright, arched in panes:
            x0, x1 = int(x * w), int((x + pw) * w)
            y0, y1 = int(y * h), int((y + ph) * h)
            sub_y, sub_x = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
            u = (sub_x - x0) / max(x1 - x0, 1)          # 0..1 across pane
            v = (sub_y - y0) / max(y1 - y0, 1)          # 0..1 down pane
            if arched:
                # rounded top: width narrows following a semicircle
                top = np.clip(1 - v / 0.34, 0, 1)
                half = 0.5 * np.sqrt(np.clip(1 - top ** 2, 0, 1))
                inside = (np.abs(u - 0.5) <= np.maximum(half, 0.5 * (v > 0.34)))
            else:
                inside = np.ones_like(u, dtype=bool)
            # amber interior: brighter toward the lower centre, curtain
            # folds as soft vertical variation, gentle per-pane noise
            light = (0.55 + 0.45 * v) * (1 - 0.35 * np.abs(u - 0.5) * 2)
            light *= 0.92 + 0.08 * np.sin(u * 22.0 + rng.uniform(0, 6))
            light *= bright
            amber = np.dstack([
                168 + 74 * light,          # warm amber, never saturated yellow
                104 + 62 * light,
                52 + 38 * light])
            alpha = inside * (0.62 + 0.30 * light) * 255
            # dark mullions: centre vertical + one horizontal, frame edge
            mullion = (np.abs(u - 0.5) < 0.045) | (np.abs(v - 0.46) < 0.030)
            edge = (u < 0.07) | (u > 0.93) | (v < 0.045) | (v > 0.955)
            amber[mullion | edge] = (38, 44, 40)
            alpha[mullion | edge] = 235
            # faint diagonal reflection across the glass
            refl = np.clip(1 - np.abs(u + v * 0.7 - 0.85) * 6, 0, 1) * 26
            amber += refl[..., None] * np.array([0.9, 0.95, 1.0])
            region = layer[y0:y1, x0:x1]
            take = alpha > region[..., 3]
            region[take] = np.dstack([amber, alpha[..., None]])[take]

        img = Image.fromarray(np.clip(layer, 0, 255).astype(np.uint8), "RGBA")
        # bushes in front of the ground floor occlude the glow there
        arr = np.asarray(img, dtype=np.float32)
        arr[..., 3] *= 1 - self.veg_mask * smoothstep(0.78, 0.84, self.yf) * 0.92
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
        # tight diffusion only: a small, weak halo hugging the glass
        glow = img.filter(ImageFilter.GaussianBlur(5))
        glow.putalpha(glow.getchannel("A").point(lambda a: int(a * 0.38)))
        glow.alpha_composite(img)
        return glow

    def _moon_reflection(self, phase, night):
        """Silver moonlight path shimmering on the sea under the moon."""
        if night <= 0.003:
            return None
        w, h = self.size
        sw, sh = w // 2, h // 2
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        xf, yf = xx / sw, yy / sh
        depth = np.clip((yf - HORIZON) / 0.35, 0, 1)
        column = np.exp(-((xf - MOON[0]) ** 2)
                        / (0.0012 + depth * 0.006))
        bands = np.clip(np.sin(yf * 210.0 - 16 * phase
                               + np.sin(xf * 60.0) * 2.0), 0, 1) ** 3
        alpha = (column * bands * depth
                 * smoothstep(0.46, 0.40, xf) * 0.50 * night)
        overlay = np.dstack([
            np.broadcast_to(np.array([205, 222, 248], dtype=np.float32),
                            (sh, sw, 3)),
            alpha[..., None] * 255])
        img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8),
                              "RGBA")
        return img.filter(ImageFilter.GaussianBlur(2)).resize(
            (w, h), Image.BICUBIC)

    # ----------------------------------------------------------------------
    def _warp_base(self, phase, base_img):
        """Cloud drift + sea ripple + vegetation sway in one soft warp."""
        # clouds: slow horizontal drift, a little vertical breathing.
        # Displacement depends mostly on height, so cloud shapes survive.
        cloud_dx = (3.2 * np.sin(phase + self.gyf * 5.0)
                    + 1.4 * np.sin(2 * phase + self.gyf * 11.0)) * self.g_sky
        cloud_dy = 0.7 * np.sin(phase + self.gxf * 3.0) * self.g_sky

        # sea: gentle waves, stronger nearer the viewer (lower in frame)
        sea_dx = self.g_depth * (
            2.0 * np.sin(6 * phase + self.gyf * 46.0 + self.gxf * 4.0)
            + 1.1 * np.sin(10 * phase - self.gyf * 78.0)) * self.g_sea
        sea_dy = self.g_depth * 0.8 * np.sin(
            7 * phase + self.gxf * 16.0 + self.gyf * 26.0) * self.g_sea

        # vegetation: barely-there sway
        veg_phase = self.gxf * 7.0 + self.gyf * 5.0
        veg_dx = 1.3 * np.sin(4 * phase + veg_phase) * self.g_veg
        veg_dy = 0.45 * np.sin(6 * phase + veg_phase * 1.4) * self.g_veg

        src_x = self.gx - (cloud_dx + sea_dx + veg_dx)
        src_y = self.gy - (cloud_dy + sea_dy + veg_dy)
        xs, ys = self.grid_xs, self.grid_ys
        mesh = []
        for j in range(len(ys) - 1):
            for i in range(len(xs) - 1):
                mesh.append(((xs[i], ys[j], xs[i + 1], ys[j + 1]),
                             (src_x[j, i], src_y[j, i],
                              src_x[j + 1, i], src_y[j + 1, i],
                              src_x[j + 1, i + 1], src_y[j + 1, i + 1],
                              src_x[j, i + 1], src_y[j, i + 1])))
        warped = base_img.transform(self.size, Image.MESH, mesh,
                                         Image.BICUBIC)
        frame = np.asarray(warped, dtype=np.float32)

        # faint broad breathing of light on the whole sea
        frame += (np.sin(3 * phase + self.yf[:, :1] * 9.0) * 2.0
                  * self.sea_mask)[..., None]
        return np.clip(frame, 0, 255), mesh

    def _boat_travel(self, t):
        """Boat offset in frame widths, following the master timeline.

        Completely off-screen left through the day, transition and night
        hold; one smooth constant-pace crossing in Phase 4; completely
        off-screen right for the ending and dawn. It never reverses and
        is never reset while visible.
        """
        tt = t % LOOP
        if tt <= BOAT_START:
            return -0.32
        if tt >= BOAT_END:
            return 0.88
        return -0.32 + 1.20 * (tt - BOAT_START) / (BOAT_END - BOAT_START)

    def _boat_layer(self, phase, t, night):
        """The sailboat sprite sailing fully from left to right."""
        x0, y0, x1, y1 = self.boat_box
        sprite = self.boat_day * (1 - night) + self.boat_night * night
        sh, sw = sprite.shape[:2]
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        # sails lean and breathe with the breeze, more higher up
        breeze = (1.7 * np.sin(9 * phase + 0.6)
                  + 0.8 * np.sin(13 * phase)) * self.sail_lift
        warped = bilinear(sprite, xx - breeze, yy)
        img = Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8), "RGBA")
        if night > 0.003:
            # a small warm lantern aboard, visible against the dark sea
            glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
            gd = ImageDraw.Draw(glow)
            gx, gy = sw * 0.60, sh * 0.875
            gd.ellipse([gx - 16, gy - 12, gx + 16, gy + 12],
                       fill=(255, 190, 105, int(120 * night)))
            gd.ellipse([gx - 3, gy - 3, gx + 3, gy + 3],
                       fill=(255, 220, 160, int(235 * night)))
            img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(5)))
        # gentle pitch around the hull, then bob on the swell
        pitch = 0.38 * math.sin(11 * phase + 0.9)
        img = img.rotate(pitch, resample=Image.BICUBIC,
                         center=(sw * 0.42, sh * 0.90))
        bob = 2.3 * math.sin(11 * phase)
        drift = self._boat_travel(t) * self.size[0]
        return img, (int(round(x0 + drift)), int(round(y0 + bob))), bob

    def _reflection_layer(self, phase, t, bob, night):
        """The boat's reflection (golden, then silver), travelling with it."""
        x0, y0, x1, y1 = self.refl_box
        sprite = self.refl_day * (1 - night) + self.refl_night * night
        sh, sw = sprite.shape[:2]
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        # sideways ripple grows with depth; brightness shimmers
        ripple = 2.4 * np.sin(16 * phase + yy * 0.30) * (yy / sh)
        warped = bilinear(sprite, xx - ripple, yy)
        warped[..., 3] *= 0.84 + 0.16 * math.sin(16 * phase + 1.0)
        img = Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8), "RGBA")
        drift = self._boat_travel(t) * self.size[0]
        return img, (int(round(x0 + drift)), int(round(y0 - bob * 0.4)))

    def _wake(self, phase, t, bob):
        """Soft foam trailing behind the stern."""
        w, h = self.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        stern_x = (0.170 + self._boat_travel(t)) * w
        stern_y = 0.812 * h + bob
        for i in range(14):
            back = i / 14
            cx = stern_x - back * 0.085 * w
            cy = stern_y + back * 0.016 * h
            spread = (0.004 + back * 0.020) * h
            dash = (0.008 + back * 0.014) * w
            wob = math.sin(16 * phase - i * 1.3) * 2.0
            alpha = int(74 * (1 - back) ** 1.5)
            for side in (-1, 1):
                d.line([(cx - dash, cy + side * spread + wob),
                        (cx + dash * 0.4, cy + side * spread * 1.15 + wob)],
                       fill=(242, 248, 246, alpha), width=2)
        return overlay.filter(ImageFilter.GaussianBlur(2))

    def _lamp_light(self, phase, night):
        """Warm glow plus a subtle sweeping beam, drawn soft and small."""
        w, h = self.size
        sw, sh = w // 4, h // 4
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        lx, ly = LAMP[0] * sw, LAMP[1] * sh
        dx, dy = (xx - lx) / sw, (yy - ly) / sw
        dist = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)

        pulse = 0.78 + 0.22 * math.sin(6 * phase)
        glow = np.exp(-dist * dist * 260.0) * (0.40 + 0.35 * night) * pulse
        glow += np.exp(-dist * dist * 2600.0) * (0.55 + 0.45 * night) * pulse

        # beam rotates smoothly, sweeping sky and ocean; at night it is
        # clearly visible, fading with distance, sides trading strength
        sweep = 0.30 * math.sin(4 * phase)
        beam = np.zeros_like(dist)
        for centre, strength in ((math.pi - sweep, 0.07 + 0.23 * night),
                                 (-sweep, 0.05 + 0.16 * night)):
            diff = np.arctan2(np.sin(ang - centre), np.cos(ang - centre))
            width = 0.045 + dist * 0.13          # beam widens as it travels
            beam += (strength * np.exp(-(diff / width) ** 2)
                     * np.exp(-dist * 1.9) * smoothstep(0.012, 0.05, dist))
        beam *= 0.72 + 0.28 * math.cos(4 * phase)
        # illuminated patch where the beam crosses the ocean
        down_left = max(0.0, math.sin(4 * phase)) ** 2
        patch = np.exp(-(((xx / sw) - 0.30) ** 2 / 0.018
                         + ((yy / sh) - 0.74) ** 2 / 0.004))
        beam += patch * 0.13 * night * down_left

        alpha = np.clip(glow + beam, 0, 0.85)
        warm = np.array([255, 205, 125], dtype=np.float32)
        overlay = np.dstack([np.broadcast_to(warm, (sh, sw, 3)),
                             alpha[..., None] * 255])
        img = Image.fromarray(overlay.astype(np.uint8), "RGBA")
        img = img.filter(ImageFilter.GaussianBlur(2)).resize(
            (w, h), Image.BICUBIC)
        return img

    # ----------------------------------------------------------------------
    def frame(self, t, out_w=1920, out_h=None, pixel_cell=4,
              pixel_strength=0.55):
        phase = 2 * math.pi * (t % LOOP) / LOOP
        night = night_amount(t)
        if night <= 0.003:
            base_img, fg_img = self.base_day_img, self.fg_day
        elif night >= 0.997:
            base_img, fg_img = self.base_night_img, self.fg_night
        else:
            base_img = Image.blend(self.base_day_img, self.base_night_img,
                                   night)
            fg_img = Image.blend(self.fg_day, self.fg_night, night)
        arr, mesh = self._warp_base(phase, base_img)
        frame = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
        # moon and twinkling stars fade in with the night
        moon = scale_alpha(self.moon_overlay, night)
        if moon is not None:
            frame.alpha_composite(moon)
        for i, layer in enumerate(self.star_layers):
            twinkle = 0.65 + 0.35 * math.sin(6 * phase + i * math.pi)
            stars = scale_alpha(layer, night * twinkle)
            if stars is not None:
                frame.alpha_composite(stars)
        moon_path = self._moon_reflection(phase, night)
        if moon_path is not None:
            frame.alpha_composite(moon_path)
        if BOAT_START < (t % LOOP) < BOAT_END:
            boat, pos, bob = self._boat_layer(phase, t, night)
            refl, refl_pos = self._reflection_layer(phase, t, bob, night)
            frame.alpha_composite(refl, refl_pos)
            frame.alpha_composite(self._wake(phase, t, bob))
            frame.alpha_composite(boat, pos)
        # shore, house, lighthouse and bushes pass in front of the boat
        frame.alpha_composite(
            fg_img.transform(self.size, Image.MESH, mesh, Image.BICUBIC))
        windows = scale_alpha(self.windows_overlay, night)
        if windows is not None:
            frame.alpha_composite(windows)
        frame.alpha_composite(self._lamp_light(phase, night))
        frame = frame.convert("RGB")

        # soft pixel aesthetic: high-quality downscale, smooth upscale,
        # blended back over the smooth frame. No grid, no dots. Done at
        # working resolution; the final upscale softens it further.
        if pixel_cell > 1 and pixel_strength > 0:
            cell = max(2, int(round(pixel_cell * frame.width / out_w)))
            small = frame.resize((max(1, frame.width // cell),
                                  max(1, frame.height // cell)),
                                 Image.BILINEAR)
            pixel = small.resize(frame.size, Image.BICUBIC)
            frame = Image.blend(frame, pixel, pixel_strength)

        # output size: photo aspect by default, centre crop if height given
        if out_h is None:
            out_h = int(round(out_w / self.aspect))
        if (out_w, out_h) != frame.size:
            scale = max(out_w / frame.width, out_h / frame.height)
            resized = frame.resize((int(round(frame.width * scale)),
                                    int(round(frame.height * scale))),
                                   Image.BILINEAR)
            left = (resized.width - out_w) // 2
            top = int((resized.height - out_h) * 0.38)
            frame = resized.crop((left, top, left + out_w, top + out_h))
        return frame


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def find_reference(explicit=None):
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [explicit] if explicit else [
        os.path.join(here, "reference.jpg"),
        os.path.join(here, "reference.png"),
        "reference.jpg", "reference.png",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise SystemExit("reference.jpg not found — keep it beside lighthouse.py "
                     "or pass --image PATH")


def export_mp4(scene, path, seconds, fps, **kw):
    # H.264 needs even dimensions; nudge the height down by a pixel if odd
    kw["out_w"] -= kw["out_w"] % 2
    if kw.get("out_h") is None:
        kw["out_h"] = int(round(kw["out_w"] / scene.aspect))
    kw["out_h"] -= kw["out_h"] % 2
    first = scene.frame(0, **kw)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{first.width}x{first.height}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
           "-movflags", "+faststart", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames = int(seconds * fps)
    try:
        for i in range(frames):
            proc.stdin.write(scene.frame(i / fps, **kw).tobytes())
    except BrokenPipeError:
        pass
    proc.stdin.close()
    proc.wait()
    if proc.returncode:
        raise SystemExit("ffmpeg failed — is it installed?")
    print(f"saved {path} ({first.width}x{first.height}, {frames} frames)")


def run_window(scene, **kw):
    import time
    import tkinter as tk

    kw.setdefault("out_w", 1152)
    root = tk.Tk()
    root.title("lighthouse.py — running")
    label = tk.Label(root, bg="#101418")
    label.pack()
    start = time.time()

    def tick():
        frame = scene.frame(time.time() - start, **kw)
        buf = io.BytesIO()
        frame.save(buf, format="PPM")
        photo = tk.PhotoImage(data=buf.getvalue())
        label.configure(image=photo)
        label.image = photo
        root.after(42, tick)          # ~24 fps target

    tick()
    root.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="The lighthouse photo, gently animated, soft pixels")
    ap.add_argument("--image", help="reference photo (default reference.jpg)")
    ap.add_argument("--mp4", metavar="PATH", help="export an MP4 loop")
    ap.add_argument("--gif", metavar="PATH", help="export an animated GIF")
    ap.add_argument("--png", metavar="PATH", help="export one still frame")
    ap.add_argument("--width", type=int, default=1920, help="output width")
    ap.add_argument("--height", type=int, default=None,
                    help="output height (centre-crops; default photo aspect)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=LOOP,
                    help="export length (default one seamless loop)")
    ap.add_argument("--time", type=float, default=0.0, help="PNG moment")
    ap.add_argument("--pixel-cell", type=int, default=4,
                    help="soft pixel size (1 = off)")
    ap.add_argument("--pixel-strength", type=float, default=0.55,
                    help="pixel blend 0..1")
    args = ap.parse_args(argv)

    scene = Scene(find_reference(args.image))
    kw = dict(out_w=args.width, out_h=args.height,
              pixel_cell=args.pixel_cell,
              pixel_strength=args.pixel_strength)

    if args.png:
        scene.frame(args.time, **kw).save(args.png)
        print(f"saved {args.png}")
    elif args.mp4:
        export_mp4(scene, args.mp4, args.seconds, args.fps, **kw)
    elif args.gif:
        frames = [scene.frame(i / args.fps, **kw)
                  for i in range(int(args.seconds * args.fps))]
        frames[0].save(args.gif, save_all=True, append_images=frames[1:],
                       duration=int(1000 / args.fps), loop=0)
        print(f"saved {args.gif} ({len(frames)} frames)")
    else:
        run_window(scene, **{**kw, "out_w": min(args.width, 1152),
                             "out_h": None})
    return 0


if __name__ == "__main__":
    sys.exit(main())
