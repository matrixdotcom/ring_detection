"""
Ring try-on that runs inside the phone's (or laptop's) browser.

    python webapp.py          # then scan the QR code with the phone (same Wi-Fi as this PC)

The page (web/) tracks the hand with MediaPipe's JavaScript hand landmarker and draws the 3D ring
with three.js, on the device itself: nothing is streamed to this PC, so it runs at the camera's
frame rate in Safari (iPhone, iPad, Mac), Chrome and Edge. This PC only serves the page, the ring
models and the hand model once (the browser loads three.js and MediaPipe's WebAssembly from the
jsDelivr CDN, so the phone needs internet the first time).

  * On this PC: http://localhost:7860 (browsers allow the camera on localhost without https).
  * On a phone: https://<this PC>:7860 - see local_https.py for the certificate: tap through the
    warning once, or install this PC's certificate from http://<this PC>:7860/ca for no warnings.

The ring models in ring_models/ are exported to web/models/ in ring space (see ring_model.py):
positions, normals and indices per part plus a catalogue, made again when a model changes.
The server-side version with edge snapping (finger width measured in the image) is app.py.
"""
import argparse
import json
import os
import shutil
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import ring_model
from front_door import FrontDoor
from local_https import ca_der, ensure_certificate, free_port, local_addresses, print_qr

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")
OUT_DIR = os.path.join(WEB_DIR, "models")
MODELS_DIR = os.path.join(HERE, "ring_models")
HAND_MODEL = os.path.join(HERE, "hand_landmarker.task")
THUMB_DIR = os.path.join(MODELS_DIR, ".cache", "thumbs")
EXPORT_VERSION = 1


def _slug(path):
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return "".join(c if c.isalnum() else "-" for c in stem).strip("-") or "ring"


def _thumbnail(model, out_path):
    """Product shot for the ring picker (needs OpenGL; the page shows the name without one)."""
    src = os.path.join(THUMB_DIR, f"{os.path.basename(model.path)}.png")
    if not os.path.exists(src) or os.path.getmtime(src) < os.path.getmtime(model.path):
        try:
            import cv2 as cv
            import main as tryon
            renderer = tryon.get_renderer()
            if renderer is None:
                return False
            os.makedirs(THUMB_DIR, exist_ok=True)
            cv.imwrite(src, renderer.thumbnail(model, 256))
        except Exception as e:  # noqa: BLE001 - a missing thumbnail is not fatal
            print(f"  (no thumbnail for {model.name}: {e})")
            return False
    shutil.copyfile(src, out_path)
    return True


def _write_bin(model, path):
    """One binary per model: per part Float32 positions, Int8 normals, Uint16/Uint32 indices,
    each 4-byte aligned. Returns the parts' layout for the catalogue."""
    chunks, parts, offset = [], [], 0

    def add(arr):
        nonlocal offset
        data = np.ascontiguousarray(arr).tobytes()
        pad = (-len(data)) % 4
        chunks.append(data + b"\0" * pad)
        start = offset
        offset += len(data) + pad
        return start

    for p in model.parts:
        n = len(p.positions)
        nrm = np.clip(np.round(p.normals * 127), -127, 127).astype(np.int8)
        idx_type = np.uint16 if n < 65536 else np.uint32
        parts.append(dict(name=p.name, kind=p.kind, color=[round(float(c), 4) for c in p.base_color],
                          metallic=round(p.metallic, 3), roughness=round(p.roughness, 3),
                          vertices=n, indices=int(p.indices.size),
                          pos=add(p.positions.astype(np.float32)), nrm=add(nrm),
                          idx=add(p.indices.astype(idx_type)), index_bytes=np.dtype(idx_type).itemsize))
    with open(path + ".part", "wb") as f:
        for c in chunks:
            f.write(c)
    os.replace(path + ".part", path)
    return parts


def export_models(verbose=True):
    """web/models/catalog.json + one .bin (and .png) per ring model; unchanged models are kept."""
    os.makedirs(OUT_DIR, exist_ok=True)
    cat_path = os.path.join(OUT_DIR, "catalog.json")
    try:
        old = {m["source"]: m for m in json.load(open(cat_path, encoding="utf8"))["models"]}
    except (OSError, ValueError, KeyError):
        old = {}
    models = []
    for path in ring_model.list_models(MODELS_DIR):
        st = os.stat(path)
        stamp = f"{EXPORT_VERSION}-{int(st.st_mtime)}-{st.st_size}"
        slug = _slug(path)
        prev = old.get(os.path.basename(path))
        if prev and prev.get("stamp") == stamp and os.path.exists(os.path.join(OUT_DIR, prev["bin"])):
            models.append(prev)
            continue
        try:
            m = ring_model.load_ring_model(path, verbose=verbose)
        except Exception as e:  # noqa: BLE001 - skip a broken model, keep the others
            print(f"  skipping {os.path.basename(path)}: {e}")
            continue
        parts = _write_bin(m, os.path.join(OUT_DIR, f"{slug}.bin"))
        thumb = f"{slug}.png" if _thumbnail(m, os.path.join(OUT_DIR, f"{slug}.png")) else None
        models.append(dict(source=os.path.basename(path), stamp=stamp, id=slug, name=m.name, credit=m.credit,
                           bin=f"{slug}.bin", thumb=thumb, extent=round(m.extent, 4),
                           outer_radius=round(m.outer_radius, 4), half_width=round(m.half_width, 4),
                           has_head=m.has_head, faces=m.faces, parts=parts))
        if verbose:
            size = os.path.getsize(os.path.join(OUT_DIR, f"{slug}.bin")) / 1e6
            print(f"  exported {m.name}: {m.faces} faces, {size:.1f} MB")
    with open(cat_path, "w", encoding="utf8") as f:
        json.dump({"models": models}, f, indent=1)
    task = os.path.join(OUT_DIR, "hand_landmarker.task")
    if not os.path.exists(task) and os.path.exists(HAND_MODEL):
        shutil.copyfile(HAND_MODEL, task)
    return models


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                      ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm",
                      ".bin": "application/octet-stream", ".task": "application/octet-stream"}

    def end_headers(self):
        path = self.path.split("?")[0]
        if path.endswith((".html", ".js", ".json", ".css", "/")):
            self.send_header("Cache-Control", "no-cache")   # page updates show up at once
        else:
            self.send_header("Cache-Control", "max-age=3600")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser(description="In-browser ring try-on (open it on a phone).")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="0.0.0.0", help="address to listen on (default: all, so phones can connect)")
    args = ap.parse_args()

    print("Preparing ring models for the browser...")
    models = export_models()
    print(f"  {len(models)} ring model(s) in {os.path.relpath(OUT_DIR, HERE)}")
    if not os.path.exists(os.path.join(OUT_DIR, "hand_landmarker.task")):
        print("  (hand_landmarker.task is missing: run main.py once to download it, or the page loads it "
              "from Google's servers)")

    addresses = local_addresses()
    certfile, keyfile = ensure_certificate(addresses)
    backend = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", backend), partial(Handler, directory=WEB_DIR))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        door = FrontDoor(args.port, backend, certfile, keyfile, host=args.host, backend_tls=False,
                         local_plain=True, ca_bytes=ca_der())
    except OSError:
        raise SystemExit(f"Port {args.port} is already in use - is app.py or webapp.py already running? "
                         f"Close it, or start this one with --port 7870.")
    door.start()

    bar = "=" * 78
    print(f"\n{bar}\n Ring Try-On (runs in the browser) is ready.\n")
    if addresses:
        url = f"https://{addresses[0]}:{args.port}"
        print(" Phone on the SAME Wi-Fi as this PC - scan this QR code with the camera app:")
        print_qr(url)
        for a in addresses:
            print(f"     https://{a}:{args.port}")
        print("\n The phone warns once that the connection is not private (this PC made the certificate):")
        print("     iPhone/iPad (Safari): Show Details -> visit this website -> Visit Website")
        print("     Android (Chrome):     Advanced -> Proceed to ... (unsafe)")
        print(" No warnings at all, iPhone: open  http://%s:%d/ca  in Safari, Allow the profile," % (addresses[0], args.port))
        print("     Settings -> Profile Downloaded -> Install, then Settings -> General -> About ->")
        print("     Certificate Trust Settings -> turn on 'Ring Try-On local CA'. (Remove it when done.)")
        print(" Not loading? Phone on the same Wi-Fi (not mobile data / guest Wi-Fi)? Python allowed in")
        print(" the Windows firewall? The first visit needs internet (three.js and MediaPipe come from a CDN).")
    print(f"\n On this PC: http://localhost:{args.port}   (Ctrl+C to stop)\n{bar}\n")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
