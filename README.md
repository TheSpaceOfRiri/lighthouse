# Lighthouse Night Animation 🌙

A peaceful, cinematic Python animation: a sunset lighthouse scene gradually
transforms into a moonlit night, and only after the night is fully
established does a sailboat slowly cross the sea from left to right.

![Night scene screenshot](assets/screenshot.png)

![Animation preview](assets/preview.gif)

▶️ Full 44-second loop: [`assets/preview.mp4`](assets/preview.mp4)

## The scene

One carefully directed 44-second timeline, looping seamlessly:

| Time | Phase |
| --- | --- |
| 0–2.5 s | **Sunset hold** — the original scene, boat absent |
| 2.5–8 s | **Transition** — sky deepens to navy/indigo, moon and stars fade in, house windows slowly illuminate, lantern grows prominent |
| 8–10.5 s | **Night hold** — moonlit clouds, gentle waves, rotating beam |
| 10.5–36.5 s | **Boat journey** — the sailboat enters from outside the left edge and crosses the entire ocean at a slow, constant pace under constant night lighting, passing behind the lighthouse and house, exiting fully on the right |
| 36.5–39.5 s | **Night ending** — quiet moonlit scene, beam still sweeping |
| 39.5–44 s | **Dawn return** — gentle fade back to sunset so the loop is seamless |

## Features

- 🌅➡️🌙 **Gradual day-to-night transformation** with smooth easing — deep
  navy sky, moonlit clouds (the original cloud shapes are preserved),
  a glowing cratered moon with a silver reflection path on the water,
  and softly twinkling stars only in clear sky
- ⛵ **Full sailboat journey** — enters from completely off-screen, bobs and
  pitches on the swell, sails breathe in the breeze, wake and reflection
  (golden at sunset, silver at night) travel with it, plus a small warm
  lantern aboard
- 🔦 **Rotating lighthouse beam** — warm golden light with soft transparency
  and distance falloff, sweeping across sky and ocean with a subtle
  illuminated patch where it crosses the water
- 🏠 **Realistic lit windows** — inset amber panes with interior-light
  gradients, curtain variation, dark mullions and frames kept visible,
  tight diffusion glow, some panes dim, ground floor occluded by bushes
- 🌊 **Living environment** — drifting clouds, rippling sea, shimmering
  reflections, gently swaying vegetation; buildings stay perfectly still
- 🎨 **Soft pixel aesthetic** — a gentle downscale → smooth-upscale blend.
  No dots, no grid, no harsh outlines, no flicker
- 🔁 **Seamless loop** — every motion is an integer number of cycles per
  loop; the first and last frames are identical

The original photograph (`reference.jpg`) is the base of the scene, so the
lighthouse architecture, house, sailboat and composition are preserved
exactly — nothing is redrawn. Regions of the photo are animated with soft
displacement fields, the sailboat is lifted out as a sprite (the sea behind
it is filled in), and a night grade is generated from the photo's own
luminance so clouds and waves keep their modelling.

## Technologies

- **Python 3**
- **NumPy** — displacement fields, masks, night grade, beam/glow maths
- **Pillow** — image warping (mesh transform), compositing, soft pixel blend
- **Tkinter** (standard library) — live preview window
- **FFmpeg** — only needed for `--mp4` export

## How to run

```bash
pip install -r requirements.txt

python lighthouse.py                    # live animated window
python lighthouse.py --mp4 out.mp4      # export 1920px, 24 fps, 44 s loop
python lighthouse.py --gif out.gif      # export an animated GIF
python lighthouse.py --png out.png --time 17   # one still frame
```

Keep `reference.jpg` beside `lighthouse.py` (or pass `--image PATH`).

### Options

```bash
python lighthouse.py --width 1920 --height 1080 --mp4 out.mp4  # 16:9 crop
python lighthouse.py --pixel-strength 0.35   # even softer pixels
python lighthouse.py --pixel-cell 6          # larger soft pixels
python lighthouse.py --fps 30 --mp4 out.mp4  # 30 fps export
```

By default the output keeps the photo's own aspect ratio at 1920 px wide.

## Project structure

```
lighthouse.py        # the whole animation (single file)
reference.jpg        # original sunset photograph the scene is built from
requirements.txt     # numpy + Pillow
assets/
  screenshot.png     # night scene still
  preview.gif        # short animated preview
  preview.mp4        # full 44-second loop
```
