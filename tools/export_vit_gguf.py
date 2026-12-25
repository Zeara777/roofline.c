#!/usr/bin/env python3
"""Export an open_clip ViT image encoder to GGUF, with reference fixtures.

Stage 01 of the ViT path. Two modes:

  --config-only   Print the architecture and preprocessing. Needs NO torch —
                  it reads open_clip_config.json from the hub at the pinned
                  revision and checks its sha256. Run this first.

  (default)       Load the model, write <out>.gguf (weights) and
                  <out>-fixtures.gguf (reference activations for the C tests).

The export reads two files and no others: the config and the weights that
fetch_pinned() has just hashed against tools/model-pins.json. They are handed
to open_clip as a local directory that holds nothing else, so the library has
no name left to resolve on the hub. Before this, open_clip was given the repo
name and asked the hub for `main` a second time: the pinned revision was
checked, and then whatever `main` was by then got loaded.

Fixtures are written as GGUF so the C test harness reads them with the loader
it already has, rather than inventing a second file format.

Setup for the full mode:
    python3.12 -m venv .venv
    .venv/bin/python -m pip install --require-hashes -r requirements.lock
    .venv/bin/python tools/export_vit_gguf.py --model hf-hub:imageomics/bioclip-2

torch + open_clip cost ~600 MB on macOS arm64 (measured); the BioCLIP-2
checkpoint is ~1.6 GB.
"""
import argparse
import hashlib
import json
import os
import re
import socket
import ssl
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_writer import GGUFWriter  # noqa: E402

ARCH = "clip-vit"

# open_clip visual.* -> our GGUF names. Every parameter must match exactly one
# rule; an unmatched key aborts the export rather than being silently dropped,
# because a missing tensor is a wrong model that still runs.
NAME_MAP = [
    (r"^conv1\.weight$",                      "v.patch_embd.weight"),
    (r"^class_embedding$",                    "v.cls_token"),
    (r"^positional_embedding$",               "v.pos_embd"),
    (r"^ln_pre\.(weight|bias)$",              r"v.ln_pre.\1"),
    (r"^ln_post\.(weight|bias)$",             r"v.ln_post.\1"),
    (r"^proj$",                               "v.proj"),
    (r"^transformer\.resblocks\.(\d+)\.ln_1\.(weight|bias)$",           r"v.blk.\1.ln1.\2"),
    (r"^transformer\.resblocks\.(\d+)\.ln_2\.(weight|bias)$",           r"v.blk.\1.ln2.\2"),
    (r"^transformer\.resblocks\.(\d+)\.attn\.in_proj_(weight|bias)$",   r"v.blk.\1.attn_qkv.\2"),
    (r"^transformer\.resblocks\.(\d+)\.attn\.out_proj\.(weight|bias)$", r"v.blk.\1.attn_out.\2"),
    (r"^transformer\.resblocks\.(\d+)\.mlp\.c_fc\.(weight|bias)$",      r"v.blk.\1.ffn_up.\2"),
    (r"^transformer\.resblocks\.(\d+)\.mlp\.c_proj\.(weight|bias)$",    r"v.blk.\1.ffn_down.\2"),
]


def map_name(k):
    for pat, rep in NAME_MAP:
        if re.match(pat, k):
            return re.sub(pat, rep, k)
    return None


def detect_activation(mlp):
    """Which GELU does this checkpoint want? Probe it, do not assume.

    open_clip_config.json does not say, and the two differ by ~2e-2 at x=-2 —
    small enough to look like a kernel bug and large enough to change an
    embedding. So run the checkpoint's own activation module on fixed inputs
    and compare against both definitions. The answer goes in the GGUF, so the
    C side reads it rather than inheriting this guess.
    """
    import math
    import torch

    act = None
    for _, mod in mlp.named_children():
        if "Linear" not in type(mod).__name__:
            act = mod
    if act is None:
        sys.exit("ABORT: no activation module found in the MLP")

    x = torch.tensor([-4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0])
    with torch.no_grad():
        got = act(x)
    exact = 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))
    quick = x * torch.sigmoid(1.702 * x)
    if torch.allclose(got, exact, atol=1e-6):
        return "gelu"
    if torch.allclose(got, quick, atol=1e-6):
        return "gelu_quick"
    sys.exit(f"ABORT: activation {type(act).__name__} matches neither GELU "
             f"nor QuickGELU: {got.tolist()}")


def detect_pooling(visual):
    """CLS token, or mean over patches? Getting this wrong still produces a
    plausible embedding, so it is recorded rather than assumed.

    open_clip spells this `pool_type` ('tok'/'avg'/'none'); older forks used a
    `global_average_pool` bool. Both are read, because a missing attribute
    silently defaulting to 'cls' would be a guess wearing a check's clothes."""
    if getattr(visual, "attn_pool", None) is not None:
        return "attn"
    pool_type = getattr(visual, "pool_type", None)
    if pool_type is not None:
        return {"tok": "cls", "avg": "mean", "none": "none"}[pool_type]
    if getattr(visual, "global_average_pool", False):
        return "mean"
    sys.exit("ABORT: cannot determine pooling — no pool_type, no global_average_pool")

def _ssl_ctx():
    """The python.org framework Python ships without root CAs wired into ssl.
    An earlier script that ran this checkpoint (unpublished, same author) hits
    the same trap; same fix."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


PINS_PATH = Path(__file__).resolve().parent / "model-pins.json"
CONFIG_NAME = "open_clip_config.json"
# The checkpoint spellings open_clip looks for in a local directory.
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pth")


def _sha256(path):
    """sha256 of a file, and which file that was: device, inode, size, mtime.
    The second value is compared again after the load (_same_file)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        st = os.fstat(fh.fileno())
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest(), (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _same_file(path, ident):
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) == ident


def load_pin(model):
    pins = json.loads(PINS_PATH.read_text()) if PINS_PATH.exists() else {}
    return pins.get(model)


def fetch_pinned(model, allow_unpinned):
    """Download the checkpoint at a pinned revision and verify it before torch
    ever opens it.

    This exists because the alternative is the trust model that failed on this
    machine in March 2026: a package pulled from a public registry over HTTPS
    and executed on the strength of the registry's word. HTTPS proves you talked
    to huggingface.co. It does not prove the repo holds what it held last week.

    Returns the pin and the verified files, {name: (real path, identity)}.
    Those paths are the only ones the export may read afterwards. Aborts on any
    mismatch — a checkpoint whose bytes changed is not a smaller problem than
    one that failed to download.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    repo = model.split("hf-hub:", 1)[-1]
    pin = load_pin(model)

    if pin is None and not allow_unpinned:
        sys.exit(f"ABORT: no pin for '{model}' in {PINS_PATH.name}.\n"
                 f"  Re-run with --allow-unpinned to fetch it and print a pin block.")

    revision = pin["revision"] if pin else None
    want = pin["files"] if pin else {}
    # open_clip asks for these two by name; keep the list in sync if that changes.
    names = list(want) or ["open_clip_config.json", "open_clip_model.safetensors"]

    got, verified, resolved = {}, {}, revision
    for name in names:
        try:
            local = hf_hub_download(repo, name, revision=revision)
        except EntryNotFoundError:
            if name in want:
                sys.exit(f"ABORT: pinned file '{name}' is not in {repo}@{revision}")
            continue
        # The cache entry is a link to a blob. Hash the blob through its real
        # path and keep that path, so that what is loaded later is the file
        # that was hashed and not whatever the link says by then.
        real = os.path.realpath(local)
        got[name], ident = _sha256(real)
        verified[name] = (real, ident)
        # The cache lays snapshots out as .../snapshots/<commit>/<name>; that
        # commit is the revision actually served, which is what we want to
        # report when the caller passed None.
        parts = Path(local).resolve().parts
        if resolved is None and "snapshots" in parts:
            resolved = parts[parts.index("snapshots") + 1]

    if pin is None:
        print("\n--- no pin on file. Add this block to tools/model-pins.json ---")
        print(json.dumps({model: {"revision": resolved,
                                  "pinned_on": "TODAY",
                                  "files": got}}, indent=2))
        sys.exit("\nABORT: refusing to export an unpinned checkpoint. "
                 "Review the block above, add it, and re-run.")

    bad = [(n, want[n], got.get(n)) for n in want if got.get(n) != want[n]]
    if bad:
        for n, w, g in bad:
            print(f"  {n}\n    expected {w}\n    got      {g or '<missing>'}",
                  file=sys.stderr)
        sys.exit("ABORT: checkpoint does not match its pin. Do NOT export this. "
                 "Either upstream changed (review it, then update the pin "
                 "deliberately) or the download was tampered with.")

    print(f"pin ok: {repo}@{revision[:12]}  "
          f"{len(want)} file(s) sha256-verified  license {pin.get('license', '?')}")
    return pin, verified


# ---- after verification: nothing is resolved again -------------------------

_NET_ATTEMPTS = []


def seal_network():
    """Refuse every name lookup and internet connection from here on, and keep
    a list of what was tried.

    Once the files are verified the export has no reason to talk to anyone. A
    library that still tries is resolving something this script did not hash,
    which is the fault this function is here for. Libraries tend to catch a
    failed request and carry on with a fallback, so the list is read again
    before anything is written (check_sealed). What it cannot see: a native
    extension that opens its own sockets.
    """
    def refuse(what, target):
        _NET_ATTEMPTS.append(f"{what} {target}")
        raise OSError(f"export_vit_gguf: {what} {target} after the files were "
                      f"verified; nothing may be resolved again")

    def guard(method):
        def guarded(self, address, *a, **k):
            if self.family in (socket.AF_INET, socket.AF_INET6):
                refuse("connect", address)
            return method(self, address, *a, **k)
        return guarded

    socket.socket.connect = guard(socket.socket.connect)
    socket.socket.connect_ex = guard(socket.socket.connect_ex)
    socket.getaddrinfo = lambda host, *a, **k: refuse("getaddrinfo", host)


def check_sealed():
    if _NET_ATTEMPTS:
        sys.exit("ABORT: the network was asked for after verification:\n  "
                 + "\n  ".join(_NET_ATTEMPTS)
                 + "\n  Nothing is written. Whatever asked was about to read "
                   "something that is not in the pin.")


def verified_config(pin, verified):
    """The config, parsed from bytes whose sha256 is checked on those bytes."""
    if CONFIG_NAME not in verified:
        sys.exit(f"ABORT: '{CONFIG_NAME}' is not among the verified files "
                 f"({sorted(verified)}). The export reads it, so it must be "
                 f"pinned in {PINS_PATH.name}.")
    raw = Path(verified[CONFIG_NAME][0]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["files"][CONFIG_NAME]:
        sys.exit(f"ABORT: {CONFIG_NAME} changed on disk after it was verified.")
    return raw, json.loads(raw)


def verified_weights(verified):
    """The one weights file of the pin. None, or more than one, is refused:
    which of two checkpoints gets loaded must not be a library's choice."""
    names = [n for n in verified if n.endswith(WEIGHT_SUFFIXES)]
    if len(names) != 1:
        sys.exit(f"ABORT: the verified files {sorted(verified)} hold "
                 f"{len(names)} weights files ({', '.join(WEIGHT_SUFFIXES)}); "
                 f"the export needs exactly one, pinned in {PINS_PATH.name}.")
    return names[0], verified[names[0]]


def check_tensors_from(path, visual):
    """Every tensor about to be exported equals, bit for bit, the tensor of
    that name in the verified file. Returns how many were compared.

    The loader between the file and the model is a library's. This states the
    result without relying on it: a checkpoint found somewhere else, a silent
    random initialisation or a converted tensor all stop here."""
    import torch
    from safetensors import safe_open
    n = 0
    with safe_open(path, framework="pt") as f:
        names = set(f.keys())
        for k, t in visual.state_dict().items():
            src = "visual." + k
            if src not in names:
                sys.exit(f"ABORT: model tensor '{src}' is not in the verified weights file")
            ref = f.get_tensor(src)
            if ref.dtype != t.dtype or ref.shape != t.shape or not torch.equal(ref, t):
                sys.exit(f"ABORT: model tensor '{src}' differs from the verified weights file")
            n += 1
    return n


def config_only(args, repo):
    """The config for --config-only, and a line that says where it came from
    and whether it is the pinned one. No torch, no huggingface_hub."""
    pin = load_pin(args.model)
    want = pin["files"].get(CONFIG_NAME) if pin else None
    if args.config_file:
        raw = Path(args.config_file).read_bytes()
        source = f"file: {args.config_file}"
    else:
        if pin is None and not args.allow_unpinned:
            sys.exit(f"ABORT: no pin for '{args.model}' in {PINS_PATH.name}.\n"
                     f"  Re-run with --allow-unpinned to read the config of `main`, unverified.")
        revision = pin["revision"] if pin else "main"
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{CONFIG_NAME}"
        with urllib.request.urlopen(url, timeout=30, context=_ssl_ctx()) as r:
            raw = r.read()
        source = f"hub: {repo}@{revision[:12]}"
    if want is None:
        source += ", UNVERIFIED: no pinned sha256 for it"
    elif hashlib.sha256(raw).hexdigest() == want:
        source += ", sha256 matches the pin"
    elif args.config_file:
        source += ", NOT the pinned config: sha256 differs"
    else:
        sys.exit(f"ABORT: {CONFIG_NAME} at {repo}@{revision} does not match its pin.")
    return json.loads(raw), source


def describe(cfg, source):
    m = cfg["model_cfg"]
    v = m["vision_cfg"]
    width, layers = v["width"], v["layers"]
    patch, image = v["patch_size"], v["image_size"]
    # open_clip derives vision heads as width // head_width, head_width default 64.
    heads = v.get("heads") or width // v.get("head_width", 64)
    mlp_ratio = v.get("mlp_ratio", 4.0)
    ffn = int(width * mlp_ratio)
    grid = image // patch
    tokens = grid * grid + 1

    print(f"--- vision tower  ({source}) ---")
    print(f"  layers            {layers}")
    print(f"  width             {width}")
    print(f"  heads             {heads}   (head_dim {width // heads})")
    print(f"  ffn               {ffn}   (mlp_ratio {mlp_ratio})")
    print(f"  patch / image     {patch} / {image}")
    print(f"  tokens            {grid}x{grid} + 1 CLS = {tokens}")
    print(f"  projection dim    {m['embed_dim']}")

    # Parameter count, derived rather than looked up.
    n  = 3 * patch * patch * width                 # patch embed conv (no bias)
    n += width                                     # class embedding
    n += tokens * width                            # position embedding
    n += 2 * width                                 # ln_pre
    per = (2 * width                               # ln_1
           + width * 3 * width + 3 * width         # qkv
           + width * width + width                 # out proj
           + 2 * width                             # ln_2
           + width * ffn + ffn                     # fc
           + ffn * width + width)                  # proj
    n += layers * per
    n += 2 * width                                 # ln_post
    n += width * m["embed_dim"]                    # visual projection
    print(f"  parameters        {n:,}")
    for label, bpw in (("fp32", 32), ("fp16", 16), ("Q8_0", 8.5), ("Q4_K", 4.5)):
        print(f"    {label:<5} {n * bpw / 8 / 1e6:>10.1f} MB")

    p = cfg.get("preprocess_cfg", {})
    print("--- preprocessing (the C side must match this exactly) ---")
    print(f"  mean   {p.get('mean')}")
    print(f"  std    {p.get('std')}")
    print(f"  interp {p.get('interpolation')}   resize {p.get('resize_mode')}")
    return dict(layers=layers, width=width, heads=heads, ffn=ffn, patch=patch,
                image=image, tokens=tokens, embed_dim=m["embed_dim"], pre=p)


def export(args):
    # Verify before torch touches the file, not after. From the next line on,
    # the verified paths are the only input and the network is refused.
    pin, verified = fetch_pinned(args.model, args.allow_unpinned)
    seal_network()

    repo = args.model.split("hf-hub:", 1)[-1]
    cfg_raw, cfg = verified_config(pin, verified)
    spec = describe(cfg, f"verified: {repo}@{pin['revision'][:12]}")
    w_name, (w_path, w_ident) = verified_weights(verified)

    import torch
    import open_clip

    print(f"\nloading {args.model} from the verified files ...")
    # A directory that holds the verified config and the verified weights and
    # nothing else. `local-dir:` makes open_clip read both from there; given
    # the repo name instead, it asks the hub for `main` again. Without
    # require_pretrained, a checkpoint it fails to find is a warning and a
    # randomly initialised model.
    with tempfile.TemporaryDirectory(prefix="roofline-verified-") as stage:
        (Path(stage) / CONFIG_NAME).write_bytes(cfg_raw)
        os.symlink(w_path, Path(stage) / w_name)
        model, _, _ = open_clip.create_model_and_transforms(
            f"local-dir:{stage}", require_pretrained=True)
    model.eval()
    visual = model.visual

    if not _same_file(w_path, w_ident):
        sys.exit(f"ABORT: {w_name} changed on disk between its verification and its load.")
    if w_name.endswith(".safetensors"):
        n = check_tensors_from(w_path, visual)
        print(f"loaded = verified: {n} tensors bit-equal to {w_name}")
    else:
        print(f"NOT CHECKED tensor by tensor: {w_name} is not a safetensors file")
    check_sealed()

    # ---- weights ----
    w = GGUFWriter(args.out)
    w.add_string("general.architecture", ARCH)
    w.add_string("general.name", args.model)
    # Attribution travels INSIDE the artifact. A .gguf gets copied away from
    # the repo that made it; a licence in a README does not follow it.
    if pin.get("license"):
        w.add_string("general.license", pin["license"])
    if pin.get("license_link"):
        w.add_string("general.license.link", pin["license_link"])
    w.add_string("general.source.url", pin.get("license_link", args.model))
    w.add_string("general.source.revision", pin["revision"])
    w.add_u32(f"{ARCH}.block_count", spec["layers"])
    w.add_u32(f"{ARCH}.embedding_length", spec["width"])
    w.add_u32(f"{ARCH}.attention.head_count", spec["heads"])
    w.add_u32(f"{ARCH}.feed_forward_length", spec["ffn"])
    w.add_u32(f"{ARCH}.patch_size", spec["patch"])
    w.add_u32(f"{ARCH}.image_size", spec["image"])
    w.add_u32(f"{ARCH}.context_length", spec["tokens"])
    w.add_u32(f"{ARCH}.projection_dim", spec["embed_dim"])
    w.add_f32(f"{ARCH}.layer_norm_epsilon", 1e-5)
    # Detected off the checkpoint, never assumed — see detect_activation.
    w.add_string(f"{ARCH}.activation", detect_activation(visual.transformer.resblocks[0].mlp))
    w.add_string(f"{ARCH}.pooling", detect_pooling(visual))
    w.add_f32_array(f"{ARCH}.preprocess.mean", spec["pre"]["mean"])
    w.add_f32_array(f"{ARCH}.preprocess.std", spec["pre"]["std"])
    w.add_string(f"{ARCH}.preprocess.interpolation", spec["pre"]["interpolation"])
    w.add_string(f"{ARCH}.preprocess.resize_mode", spec["pre"]["resize_mode"])

    unmapped, n_par = [], 0
    for k, t in visual.state_dict().items():
        name = map_name(k)
        if name is None:
            unmapped.append(k)
            continue
        w.add_tensor(name, t.detach().cpu().float().numpy(), dtype=args.dtype)
        n_par += t.numel()
    if unmapped:
        sys.exit(f"ABORT: {len(unmapped)} unmapped parameter(s): {unmapped[:8]}")

    total = w.write()
    print(f"wrote {args.out}  ({n_par:,} params, {total/1e6:.1f} MB, {args.dtype})")

    # ---- reference fixtures ----
    # A seeded synthetic image, so the fixture is reproducible without shipping
    # a photo. Real-image parity is a separate check once the C path runs.
    g = torch.Generator().manual_seed(0)
    px = torch.randn(1, 3, spec["image"], spec["image"], generator=g)

    taps = {}
    hooks = [
        visual.ln_pre.register_forward_hook(lambda m, i, o: taps.update(ln_pre=o)),
        visual.transformer.resblocks[0].register_forward_hook(lambda m, i, o: taps.update(blk0=o)),
        visual.transformer.resblocks[-1].register_forward_hook(lambda m, i, o: taps.update(blk_last=o)),
        visual.ln_post.register_forward_hook(lambda m, i, o: taps.update(ln_post=o)),
    ]
    with torch.no_grad():
        emb = visual(px)
    for h in hooks:
        h.remove()

    f = GGUFWriter(args.out.replace(".gguf", "-fixtures.gguf"))
    f.add_string("general.architecture", ARCH + "-fixtures")
    f.add_string("general.name", f"reference activations for {args.model}")
    f.add_u32("fixtures.seed", 0)
    f.add_tensor("input.pixels", px.numpy())
    for k, v in taps.items():
        a = v[0] if isinstance(v, tuple) else v
        f.add_tensor(f"ref.{k}", a.detach().cpu().float().numpy())
    f.add_tensor("ref.embedding", emb.detach().cpu().float().numpy())
    n = emb / emb.norm(dim=-1, keepdim=True)
    f.add_tensor("ref.embedding_normalized", n.detach().cpu().float().numpy())
    check_sealed()
    tot = f.write()
    print(f"wrote {f.path}  ({tot/1e3:.1f} KB)")
    print(f"  embedding norm {float(emb.norm()):.6f}  first 4 {emb[0,:4].tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hf-hub:imageomics/bioclip-2")
    ap.add_argument("--out", default="bioclip2-vit-l14-f16.gguf")
    ap.add_argument("--dtype", default="f16", choices=["f32", "f16"])
    ap.add_argument("--config-only", action="store_true",
                    help="print the architecture without loading torch")
    ap.add_argument("--config-file",
                    help="with --config-only: read open_clip_config.json from "
                         "this file instead of the hub")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="fetch a checkpoint with no pin and print a pin block "
                         "to add to model-pins.json (still refuses to export)")
    args = ap.parse_args()

    repo = args.model.split("hf-hub:", 1)[-1]
    if args.config_only:
        cfg, source = config_only(args, repo)
        describe(cfg, source)
        print("\n(config only — pass no --config-only to export)")
        return
    if args.config_file:
        sys.exit("ABORT: --config-file goes with --config-only. An export reads "
                 "the config it has verified against the pin, and no other.")
    export(args)


# Guarded so that an import (a test, a linter, a quick look in a REPL) only
# defines the functions. Without it, importing this file started a real export
# and a checkpoint download.
if __name__ == "__main__":
    main()
