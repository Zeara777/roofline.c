#!/usr/bin/env python3
"""Golden vectors for preprocessing: pixels in, encoder tensor out.

The reference is PIL, because open_clip's eval transform is

    Resize(224, BICUBIC) -> CenterCrop(224) -> RGB -> ToTensor -> Normalize

and torchvision hands a PIL image straight to `Image.resize`. PIL resamples
8-bit images in 22-bit fixed point and clips to a byte after each pass, so the
C side reproduces that arithmetic exactly and the gate is byte equality rather
than a tolerance — see src/image.h for why a tolerance would be useless here.

Needs numpy and pillow. If torch and open_clip are importable it also asserts
that this file's own reference equals the transform open_clip actually builds,
so the fixture cannot drift from the library it is standing in for.

    .venv/bin/python tools/gen_image_fixtures.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_writer import GGUFWriter  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "image.gguf"
PPM = OUT.parent / "photo.ppm"

# BioCLIP-2's, from its preprocess_cfg — the same numbers the exporter writes
# into every model file as clip-vit.preprocess.{mean,std}.
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)

rng = np.random.default_rng(0)


def noise(w, h):
    """Full-range noise: the hardest case for a resampler, and the one where a
    wrong filter or a wrong support width shows up immediately."""
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def checker(w, h, cell=7):
    """Hard edges, so bicubic's negative lobes overshoot past 0 and 255 and the
    clipping path is exercised. A float implementation that forgets to clip
    between passes disagrees here first."""
    yy, xx = np.mgrid[0:h, 0:w]
    on = ((yy // cell + xx // cell) % 2).astype(np.uint8) * 255
    img = np.stack([on, 255 - on, (on // 2 + 40).astype(np.uint8)], axis=-1)
    return np.ascontiguousarray(img, dtype=np.uint8)


def gradient(w, h):
    """Smooth, so any systematic bias in the coefficients shows as a shift."""
    yy, xx = np.mgrid[0:h, 0:w]
    r = (255 * xx / max(w - 1, 1)).astype(np.uint8)
    g = (255 * yy / max(h - 1, 1)).astype(np.uint8)
    b = ((r.astype(np.uint16) + g) // 2).astype(np.uint8)
    return np.ascontiguousarray(np.stack([r, g, b], axis=-1), dtype=np.uint8)


def blob(w, h):
    """Photograph-ish: smooth low-frequency structure plus a little grain."""
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w * 0.4, h * 0.6
    d = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
    base = np.clip(255 * (1.0 - d * 1.7), 0, 255)
    out = np.stack([base, base * 0.75 + 30, base * 0.5 + 60], axis=-1)
    out = out + rng.normal(0, 6, size=out.shape)
    return np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8))


def resized_size(w, h, target):
    """torchvision's _compute_resized_output_size for a scalar size: the short
    side becomes `target`, the long side is int(target * long / short),
    truncated. Rounding instead disagrees on about half of all input sizes."""
    shorter, longer = (w, h) if w <= h else (h, w)
    new_long = int(target * longer / shorter)
    return (target, new_long) if w <= h else (new_long, target)


def reference(arr, target):
    """The whole pipeline in PIL + numpy, stage by stage."""
    h, w = arr.shape[:2]
    img = Image.fromarray(arr, "RGB")
    nw, nh = resized_size(w, h, target)
    rs = img.resize((nw, nh), Image.BICUBIC)

    # torchvision CenterCrop: round-half-to-even offsets.
    left = int(round((nw - target) / 2.0))
    top = int(round((nh - target) / 2.0))
    cr = rs.crop((left, top, left + target, top + target))

    # ToTensor: HWC uint8 -> CHW float32 / 255. Normalize: sub then div, fp32.
    t = np.asarray(cr, dtype=np.uint8).astype(np.float32) / np.float32(255)
    t = np.transpose(t, (2, 0, 1)).copy()
    for c in range(3):
        t[c] = (t[c] - np.float32(MEAN[c])) / np.float32(STD[c])
    return np.asarray(rs, dtype=np.uint8), np.asarray(cr, dtype=np.uint8), t


def cross_check(arr, target):
    """Assert this file's reference IS open_clip's transform, when it can be
    imported. Equality, not closeness: both paths are the same arithmetic."""
    try:
        import torch  # noqa: F401
        from open_clip.transform import image_transform
    except Exception as e:  # pragma: no cover - depends on the venv
        print(f"  (skipped open_clip cross-check: {type(e).__name__}: {e})")
        return
    tf = image_transform(target, is_train=False, mean=MEAN, std=STD,
                         resize_mode="shortest", interpolation="bicubic")
    theirs = tf(Image.fromarray(arr, "RGB")).numpy()
    _, _, ours = reference(arr, target)
    if not np.array_equal(theirs, ours):
        worst = float(np.max(np.abs(theirs - ours)))
        sys.exit(f"ABORT: reference disagrees with open_clip's transform "
                 f"(max |diff| {worst:.3e}) — the fixture would gate the wrong thing")
    print(f"  cross-check vs open_clip's own transform: exact ({theirs.shape})")


# name, builder, width, height, target, store the f32 tensor?
CASES = [
    ("noise_land", noise, 64, 48, 32, True),    # landscape, downscale
    ("checker_port", checker, 48, 64, 32, False),  # portrait, hard edges
    ("grad_square", gradient, 32, 32, 32, False),  # identity: both passes skipped
    ("noise_wide", noise, 100, 57, 32, False),  # strong downscale, odd sizes
    ("blob_up", blob, 37, 53, 40, False),       # UPscale: filterscale pinned to 1
    ("photo", blob, 320, 240, 224, True),       # the real shape of the thing
]


def build_case(want):
    """Rebuild one case's input array. The generators are seeded from one shared
    rng consumed in CASES order, so this replays that order rather than calling
    the builder directly — the arrays must match the ones written above."""
    local = np.random.default_rng(0)
    global rng
    saved, rng = rng, local
    try:
        out = None
        for name, build, iw, ih, _t, _k in CASES:
            arr = build(iw, ih)
            if name == want:
                out = arr
        if out is None:
            raise KeyError(want)
        return out
    finally:
        rng = saved


def main():
    w = GGUFWriter(str(OUT))
    w.add_string("general.architecture", "clip-vit-image-fixtures")
    w.add_string("general.name", "preprocessing golden vectors (PIL reference)")
    w.add_f32_array("preprocess.mean", MEAN)
    w.add_f32_array("preprocess.std", STD)
    w.add_string_array("cases", [c[0] for c in CASES])

    for name, build, iw, ih, target, keep_tensor in CASES:
        arr = build(iw, ih)
        assert arr.shape == (ih, iw, 3) and arr.dtype == np.uint8
        rs, cr, t = reference(arr, target)
        nw, nh = resized_size(iw, ih, target)

        w.add_u32(f"case.{name}.w", iw)
        w.add_u32(f"case.{name}.h", ih)
        w.add_u32(f"case.{name}.target", target)
        w.add_u32(f"case.{name}.resized_w", nw)
        w.add_u32(f"case.{name}.resized_h", nh)
        w.add_tensor(f"in.{name}", arr, dtype="u8")
        w.add_tensor(f"ref.resized.{name}", rs, dtype="u8")
        w.add_tensor(f"ref.crop.{name}", cr, dtype="u8")
        if keep_tensor:
            w.add_tensor(f"ref.tensor.{name}", t, dtype="f32")
        print(f"  {name:12s} {iw}x{ih} -> resize {nw}x{nh} -> crop {target}"
              f"{'  + tensor' if keep_tensor else ''}")
        if target == 224:
            cross_check(arr, target)

    total = w.write()
    print(f"wrote {OUT}  ({total/1e3:.1f} KB)")

    # The same pixels again as a binary P6, so src/ppm.c has a real file to be
    # gated on: decoding it must reproduce `in.photo` byte for byte. Written
    # here rather than by hand so the two can never drift apart.
    photo = build_case("photo")
    with open(PPM, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (photo.shape[1], photo.shape[0]))
        f.write(photo.tobytes())
    print(f"wrote {PPM}  ({PPM.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
