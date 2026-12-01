"""
Ring try-on in the browser - open it on a phone, point the camera at your hand, pick a ring.

    python app.py              # then scan the QR code it prints with the phone (same Wi-Fi),
                               # or open https://<this PC's address>:7860
    python app.py --share      # public https://....gradio.live link instead, for a phone that is
                               # not on the same network (video goes through Gradio's relay
                               # servers: much slower)

The phone's camera frames are streamed to this PC, which finds the hand (MediaPipe), fits the
ring to the finger and renders the 3D ring model on it (OpenGL), and streams the result back.
Every browser tab gets its own tracker, so several phones can try rings at the same time.

Phones only let a web page use the camera over HTTPS, so on first start the app makes a
self-signed certificate for this PC's addresses (in .certs/). The phone warns about it once:
Android Chrome: "Advanced" -> "Proceed to ... (unsafe)"; iPhone Safari: "Show Details" -> "visit
this website" -> "Visit Website". An address typed without https:// is redirected to https://
(front_door.py). If the phone can't reach the page at all, check that it is on the same Wi-Fi
(not mobile data, not a guest network) and allow Python through the Windows firewall.
"""
import argparse
import os
import threading
import time

import cv2 as cv
import gradio as gr
import numpy as np

import main as tryon
import ring_model
from front_door import FrontDoor
from local_https import ca_der, ensure_certificate, free_port, local_addresses, print_qr

HERE = os.path.dirname(os.path.abspath(__file__))
THUMB_DIR = os.path.join(tryon.RING_MODELS_DIR, ".cache", "thumbs")
MAX_SIDE = 1280            # larger camera frames are scaled down first
SESSION_IDLE_S = 120       # a tab that sent no frame for this long gives its tracker back
AS_DESIGNED = "As designed"
FINGER_NAMES = list(tryon.FINGERS)


# ----------------------------------------------------------------------------- rings

class Catalogue:
    """The ring models, loaded once, with a product shot of each for the gallery."""

    def __init__(self, folder):
        self.models = []
        for path in ring_model.list_models(folder):
            try:
                self.models.append(ring_model.load_ring_model(path))
            except Exception as e:  # a broken file shouldn't stop the app
                print(f"  skipping {os.path.basename(path)}: {e}")
        renderer = tryon.get_renderer()
        self.three_d = renderer is not None and bool(self.models)
        # Product shots as files served as static files: Gradio's cache (cleaned every minute,
        # see build_app) would delete them under the gallery.
        os.makedirs(THUMB_DIR, exist_ok=True)
        self.thumbs = []
        for m in self.models:
            if renderer is not None:
                renderer.preload(m)
                path = os.path.join(THUMB_DIR, f"{os.path.basename(m.path)}.png")
                cv.imwrite(path, renderer.thumbnail(m, 256))
                self.thumbs.append(path)
        if not self.three_d:
            self.models = []

    def gallery(self):
        return [(img, m.name) for img, m in zip(self.thumbs, self.models)]

    def credit(self, index):
        if not self.models:
            return "3D rendering is not available on this PC: the ring is drawn with lines."
        m = self.models[index]
        text = f"**{m.name}**"
        if m.credit:
            text += f"  \n<small>3D model: {m.credit}</small>"
        return text


# ----------------------------------------------------------------------------- sessions

class Session:
    def __init__(self):
        self.tracker = tryon.RingTracker(num_hands=1, mirrored=False)
        self.tracker.show_label = False
        self.lock = threading.Lock()
        self.last_seen = time.monotonic()
        self.prev_frame_t = None
        self.fps = 0.0
        self.proc_ms = 0.0
        self.info = []
        self.last_output = None
        self.size = None


class Sessions:
    def __init__(self):
        self._sessions = {}
        self._lock = threading.Lock()
        threading.Thread(target=self._reaper, daemon=True).start()

    def get(self, key, create=True):
        with self._lock:
            s = self._sessions.get(key)
            if s is None and create:
                s = self._sessions[key] = Session()
            return s

    def drop(self, key):
        with self._lock:
            s = self._sessions.pop(key, None)
        if s is not None:
            with s.lock:
                s.tracker.close()

    def _reaper(self):
        while True:
            time.sleep(30)
            now = time.monotonic()
            with self._lock:
                idle = [k for k, s in self._sessions.items() if now - s.last_seen > SESSION_IDLE_S]
            for k in idle:
                self.drop(k)

    def __len__(self):
        return len(self._sessions)


# Where phones can open the app, filled in once the server is running (shown on the page).
LINKS = {"lan": [], "public": None}

CERT_STEPS = ("The phone warns once that the connection is not private - this PC made its own "
              "certificate. iPhone (Safari): Show Details &rarr; visit this website &rarr; Visit Website. "
              "Android (Chrome): Advanced &rarr; Proceed to &hellip; (unsafe). Then allow the camera.")

# iPhone Safari only plays a camera stream inside the page if the <video> has playsinline, which
# Gradio's webcam doesn't set: without it the frames sent to the server stay black.
IOS_VIDEO_FIX = """<script>
(() => {
  const fix = v => { v.setAttribute('playsinline', ''); v.setAttribute('webkit-playsinline', '');
                     v.playsInline = true; v.muted = true; v.setAttribute('autoplay', ''); };
  new MutationObserver(ms => { for (const m of ms) for (const n of m.addedNodes) {
      if (n.nodeType !== 1) continue;
      if (n.tagName === 'VIDEO') fix(n);
      if (n.querySelectorAll) n.querySelectorAll('video').forEach(fix);
  } }).observe(document.documentElement, {childList: true, subtree: true});
})();
</script>"""


def qr_png_b64(url):
    import base64
    import io
    import qrcode
    img = qrcode.make(url, box_size=6, border=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def phone_box():
    """HTML for the "open on a phone" panel: QR codes of the links phones can use."""
    items = []
    if LINKS["public"]:
        items.append(("Any phone, any network (public link, slower)", LINKS["public"], False))
    for url in LINKS["lan"]:
        items.append(("Phone on the same Wi-Fi as this PC", url, True))
    if not items:
        return "Start the app without --no-https to use it on a phone."
    html = ['<div style="display:flex;flex-wrap:wrap;gap:18px">']
    for label, url, _ in items:
        html.append(f'<div style="text-align:center;max-width:240px"><img alt="QR code" style="width:200px;'
                    f'height:200px;image-rendering:pixelated" src="data:image/png;base64,{qr_png_b64(url)}"/>'
                    f'<div style="font-size:0.85em">{label}<br><b>{url}</b></div></div>')
    html.append("</div>")
    if any(lan for _, _, lan in items):
        html.append(f'<p style="font-size:0.85em">Scan with the phone\'s camera app. {CERT_STEPS}</p>')
    return "".join(html)


def build_app(catalogue, sessions):
    models = catalogue.models

    def configure(tracker, model_index, metal, finger, size, position, snap, mirror, debug):
        model = models[model_index] if models and 0 <= model_index < len(models) else None
        if tracker.model is not model:
            tracker.set_model(model)
        tracker.metal = None if metal == AS_DESIGNED else metal
        if finger in tryon.FINGERS:
            tracker.finger = finger
        tracker.size = float(size) / 100.0
        tracker.position = float(position)
        tracker.snap = bool(snap)
        tracker.debug = bool(debug)
        if tracker.mirrored != bool(mirror):
            tracker.mirrored = bool(mirror)
            for track in tracker.tracks:   # the Left/Right vote was made for the other view
                track.p_right, track.label = None, None

    def process(frame, model_index, metal, finger, size, position, snap, mirror, debug,
                request: gr.Request):
        if frame is None:
            return None
        session = sessions.get(request.session_hash)
        with session.lock:
            t0 = time.monotonic()
            session.last_seen = t0
            h, w = frame.shape[:2]
            scale = min(1.0, MAX_SIDE / max(h, w))
            if scale < 1.0:
                frame = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            bgr = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
            if mirror:
                bgr = cv.flip(bgr, 1)
            configure(session.tracker, model_index, metal, finger, size, position, snap, mirror, debug)
            if session.size not in (None, bgr.shape[:2]):   # camera switched or phone turned
                session.tracker.reset()
            session.size = bgr.shape[:2]
            try:
                session.info = session.tracker.process(bgr, t=t0)
            except Exception as e:  # keep the stream alive; show what went wrong
                session.info = []
                tryon.draw_bar(bgr, f"Error: {e}", color=(80, 80, 255))
            out = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
            session.last_output = out
            now = time.monotonic()
            session.proc_ms = 0.9 * session.proc_ms + 0.1 * (now - t0) * 1000 if session.proc_ms else (now - t0) * 1000
            if session.prev_frame_t is not None:
                dt = max(now - session.prev_frame_t, 1e-3)
                session.fps = 0.9 * session.fps + 0.1 / dt if session.fps else 1 / dt
            session.prev_frame_t = now
            return out

    def status(request: gr.Request):
        s = sessions.get(request.session_hash, create=False)
        if s is None or s.prev_frame_t is None:
            return ("Tap **the camera button** in the Camera box, allow the camera, then show the "
                    "**back of your hand** with the fingers spread.")
        if time.monotonic() - s.prev_frame_t > 3:
            return "Camera stopped. Tap the camera button to start again."
        line = f"{s.fps:.0f} FPS (processing {s.proc_ms:.0f} ms)"
        if not s.info:
            return line + " · **no hand found** - show your whole hand, fingers spread"
        hand = s.info[0]
        fit = hand.get("edge_fit") or {}
        conf = f", fit {fit['confidence']:.0%}" if fit.get("ok") else ""
        side = "palm" if hand["palm_facing_camera"] else "back of hand"
        text = (f"{line} · {hand['hand']} hand, {hand['finger']} finger ({side}) · finger "
                f"{hand['finger_width_px']:.0f} px wide{conf}")
        if not hand["hand_in_view"]:
            text += " · **move your hand back: keep all of it in view**"
        elif hand["ring_alpha"] < 0.5:
            text += " · ring hidden: the finger is covered or turned away"
        return text

    def pick(evt: gr.SelectData):
        return evt.index, catalogue.credit(evt.index)

    def snapshot(request: gr.Request):
        s = sessions.get(request.session_hash, create=False)
        return None if s is None else s.last_output

    def reset_fit(request: gr.Request):
        s = sessions.get(request.session_hash, create=False)
        if s is not None:
            with s.lock:
                s.tracker.k.clear()
                s.tracker.reset()
        return "Fit reset: the app measures the finger again."

    def on_unload(request: gr.Request):
        sessions.drop(request.session_hash)

    # every output frame becomes a file in Gradio's cache: delete them after a minute
    with gr.Blocks(title="Ring Try-On", delete_cache=(60, 60)) as demo:
        gr.Markdown("## 💍 Ring Try-On\nPoint the camera at your hand, back of the hand toward the camera, "
                    "fingers spread. Pick a ring below.", elem_id="intro")
        model_state = gr.State(0)
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=320):
                view = gr.Image(label="Try-on", show_label=False, streaming=True, format="jpeg",
                                interactive=False, buttons=["fullscreen"], elem_id="view", height=560)
                status_md = gr.Markdown("Starting...", elem_id="status")
                cam = gr.Image(label="Camera - tap the button to start", sources=["webcam"], streaming=True,
                               type="numpy", height=220, elem_id="cam",
                               webcam_options=gr.WebcamOptions(mirror=False, constraints={"video": {
                                   "width": {"ideal": 960}, "height": {"ideal": 540},
                                   "facingMode": "environment"}}))
            with gr.Column(scale=2, min_width=300):
                if models:
                    gallery = gr.Gallery(value=catalogue.gallery(), label="Rings", columns=3, height=190,
                                         allow_preview=False, object_fit="contain", selected_index=0,
                                         elem_id="rings", interactive=False)
                credit_md = gr.Markdown(catalogue.credit(0))
                metal = gr.Radio([AS_DESIGNED, *ring_model.METALS], value=AS_DESIGNED, label="Metal")
                with gr.Accordion("Fit", open=True):
                    finger = gr.Radio(FINGER_NAMES, value="Ring", label="Finger")
                    size = gr.Slider(70, 140, value=100, step=1, label="Ring size (% of the measured finger)")
                    position = gr.Slider(0.3, 0.9, value=tryon.RING_POSITION, step=0.01,
                                         label="Position on the finger (0 = knuckle, 1 = next joint)")
                with gr.Accordion("Camera & display", open=False):
                    mirror = gr.Checkbox(False, label="Mirror the view (for the front / selfie camera)")
                    snap = gr.Checkbox(True, label="Edge snapping (measure the finger's real width in the image)")
                    debug = gr.Checkbox(False, label="Show hand landmarks and measured finger edges")
                    reset = gr.Button("Measure the finger again", size="sm")
                with gr.Row():
                    snap_btn = gr.Button("📸 Snapshot", variant="primary")
                shot = gr.Image(label="Snapshot", interactive=False, format="jpeg", buttons=["download"],
                                height=260)
                with gr.Accordion("📱 Open on a phone", open=False):
                    phone_html = gr.HTML()

        inputs = [cam, model_state, metal, finger, size, position, snap, mirror, debug]
        cam.stream(process, inputs=inputs, outputs=[view], stream_every=0.02, time_limit=None,
                   concurrency_limit=4, show_progress="hidden")
        if models:
            gallery.select(pick, outputs=[model_state, credit_md], show_progress="hidden")
        snap_btn.click(snapshot, outputs=[shot], show_progress="hidden")
        reset.click(reset_fit, outputs=[status_md], show_progress="hidden")
        gr.Timer(1.0).tick(status, outputs=[status_md], show_progress="hidden")
        demo.load(phone_box, outputs=[phone_html], show_progress="hidden")
        demo.unload(on_unload)
    return demo


CSS = """
#intro h2 {margin-bottom: 0.2em}
#view {background: #111}
#status {min-height: 2.6em; font-size: 0.92em}
#cam {max-width: 420px}
#rings .thumbnail-item {background: #fff}
@media (max-width: 700px) {
  .gradio-container {padding: 6px !important}
  #view {height: auto !important}
  #view img {max-height: 70vh; object-fit: contain}
}
"""


def main():
    ap = argparse.ArgumentParser(description="Ring try-on web app (open it on a phone).")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="0.0.0.0", help="address to listen on (default: all, so phones can connect)")
    ap.add_argument("--share", action="store_true",
                    help="public https://....gradio.live link for a phone on another network (much slower: "
                         "the video goes through Gradio's relay servers)")
    ap.add_argument("--no-https", action="store_true",
                    help="plain http (only works on this PC: phones need https for the camera)")
    ap.add_argument("--models", default=tryon.RING_MODELS_DIR, help="folder with ring models (.glb, .obj, ...)")
    args = ap.parse_args()

    print("Loading ring models...")
    catalogue = Catalogue(args.models)
    print(f"  {len(catalogue.models)} ring model(s)" +
          (f", rendered with {tryon.get_renderer().info}" if catalogue.three_d else " (3D off: line rings)"))
    tryon.ensure_model()
    gr.set_static_paths(paths=[THUMB_DIR])
    demo = build_app(catalogue, Sessions())
    demo.queue(default_concurrency_limit=4)
    style = dict(theme=gr.themes.Soft(primary_hue="amber", secondary_hue="stone", neutral_hue="stone"),
                 css=CSS, head=IOS_VIDEO_FIX, show_error=True, prevent_thread_lock=True, quiet=True)

    addresses = local_addresses()
    if args.share or args.no_https:
        # Gradio's share tunnel forwards plain http, so the server itself must be plain http
        _, _, share_url = demo.launch(server_name=args.host, server_port=args.port, share=args.share, **style)
        LINKS["public"] = share_url
        local = f"http://localhost:{args.port}"
    else:
        certfile, keyfile = ensure_certificate(addresses)
        backend = free_port()
        try:
            door = FrontDoor(args.port, backend, certfile, keyfile, host=args.host, ca_bytes=ca_der())
        except OSError:
            raise SystemExit(f"Port {args.port} is already in use - is the app already running? "
                             f"Close it, or start this one with --port 7870.")
        demo.launch(server_name="127.0.0.1", server_port=backend, ssl_certfile=certfile, ssl_keyfile=keyfile,
                    ssl_verify=False, **style)
        door.start()
        LINKS["lan"] = [f"https://{a}:{args.port}" for a in addresses]
        local = f"https://localhost:{args.port}"

    bar = "=" * 78
    print(f"\n{bar}\n Ring Try-On is running.\n")
    if LINKS["public"]:
        print(f" Any phone (public link, works on mobile data too; slower):\n     {LINKS['public']}")
        print_qr(LINKS["public"])
        print(" Anyone with this link can use the app while it runs (Ctrl+C stops it).\n")
    elif args.share:
        print(" The public link could not be made (no internet, or the firewall/antivirus blocked\n"
              " Gradio's tunnel program). Run without --share to use the phone on the same Wi-Fi.\n")
    if LINKS["lan"]:
        print(" On a phone on the SAME Wi-Fi as this PC - scan this QR code with the camera app:")
        print_qr(LINKS["lan"][0])
        for url in LINKS["lan"]:
            print(f"     {url}")
        print("\n The phone warns once that the connection is not private (this PC made its own certificate):")
        print("     iPhone (Safari):  Show Details -> visit this website -> Visit Website")
        print(f"     (or once, no warnings after: open http://{addresses[0]}:{args.port}/ca on the iPhone,\n"
              "      install the profile and turn it on in Settings > General > About > Certificate Trust Settings)")
        print("     Android (Chrome): Advanced -> Proceed to ... (unsafe)")
        print(" Then allow the camera, tap the camera button and show the back of your hand.")
        print(" Not loading on the phone? Same Wi-Fi (not mobile data / guest Wi-Fi)? Python allowed in the")
        print(" Windows firewall? Phone on a different network: run  python app.py --share")
    print(f"\n On this PC: {local}\n{bar}\n")
    try:
        demo.block_thread()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
