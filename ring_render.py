"""
Draw 3D ring models onto camera frames with OpenGL (moderngl, off-screen).

    renderer = RingRenderer()                   # raises RuntimeError without OpenGL 3.3
    renderer.render(frame_bgr, [RingJob(...)])  # draws in place

Coordinates are the tracker's: pixels, x right, y down, z away from the camera, seen through an
orthographic camera (a ring is small next to its distance from the camera). A RingJob puts the
model's ring space (see ring_model.py) on the finger: +z along the finger, +y on the back of the
finger, scaled to the ring's inner radius in pixels.

Per frame, for each ring, only a square around it is rendered (multisampled), read back and
blended in:
  * the finger is drawn into the depth buffer only (a capsule just inside the ring), so the half of
    the band behind the finger is hidden, and so are the other fingers and the palm (capsules from
    the landmarks, pushed back a little so a neighbour never cuts into a ring in front of it);
  * metal: GGX highlights from three lights plus reflections of a studio environment (bright
    soft boxes over a darker floor, the look of jewellery photography), tinted and exposed to
    match the camera frame so the ring sits in the scene;
  * stones: faceted normals, Fresnel reflection, a fake refraction with a little dispersion and
    sparkle from the lights;
  * a soft contact shadow on the finger next to the band, and motion blur along the ring's
    on-screen motion so it smears like the finger does in a fast-moving frame.

All GL calls run on one worker thread that owns the context, so any thread may call render().
"""
import concurrent.futures
import dataclasses
import math
import queue
import threading

import cv2 as cv
import numpy as np

from ring_model import METALS

MSAA = 4
LIGHTS = [  # direction toward the light (x right, y down, z away from the camera), colour
    ((-0.45, -0.75, -0.50), (2.6, 2.5, 2.4)),   # key: upper left, in front
    ((0.75, -0.15, -0.65), (0.9, 0.95, 1.0)),   # fill: right
    ((0.15, -0.60, 0.80), (1.4, 1.4, 1.4)),     # rim: behind, catches the top edge
]

RING_VS = """
#version 330
uniform mat3 u_rot;
uniform float u_scale;
uniform vec3 u_centre;
uniform vec4 u_roi;
uniform vec2 u_depth;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_pos;
out vec3 v_nrm;
void main() {
    vec3 p = u_centre + u_scale * (u_rot * in_pos);
    v_pos = p;
    v_nrm = u_rot * in_normal;
    gl_Position = vec4(2.0 * (p.x - u_roi.x) / u_roi.z - 1.0, 2.0 * (p.y - u_roi.y) / u_roi.w - 1.0,
                       (p.z - u_depth.x) / u_depth.y, 1.0);
}
"""

RING_FS = """
#version 330
uniform sampler2D u_env;
uniform float u_lod_max;
uniform vec3 u_tint;
uniform float u_exposure;
uniform vec3 u_base;
uniform float u_metallic;
uniform float u_rough;
uniform int u_gem;
uniform float u_ior;
uniform vec3 u_ldir[3];
uniform vec3 u_lcol[3];
in vec3 v_pos;
in vec3 v_nrm;
out vec4 f_color;

const float PI = 3.14159265;
const vec3 V = vec3(0.0, 0.0, -1.0);   // toward the camera

vec3 env(vec3 d, float lod) {
    float u = atan(d.x, -d.z) * (0.5 / PI) + 0.5;
    float v = acos(clamp(-d.y, -1.0, 1.0)) / PI;
    return textureLod(u_env, vec2(u, v), lod).rgb * u_tint;
}

vec3 gem_env(vec3 d, float lod) {
    // a stone mostly shows what is in front of it: the dark camera and the person behind it
    // (photographers add a black card for the same contrast)
    float dark = smoothstep(0.55, 0.92, -d.z);
    return env(d, lod) * (1.0 - 0.92 * dark);
}

float d_ggx(float NoH, float a) {
    float a2 = a * a;
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

float vis_smith(float NoV, float NoL, float a) {   // G / (4 NoV NoL), Schlick-GGX
    float k = 0.5 * a;
    return 0.25 / ((NoV * (1.0 - k) + k) * (NoL * (1.0 - k) + k));
}

vec2 env_brdf(float NoV, float r) {                 // Karis' analytic split-sum fit
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 q = r * c0 + c1;
    float a004 = min(q.x * q.x, exp2(-9.28 * NoV)) * q.x + q.y;
    return vec2(-1.04, 1.04) * a004 + q.zw;
}

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = u_gem == 1 ? normalize(cross(dFdx(v_pos), dFdy(v_pos))) : normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;                     // double-sided
    float NoV = max(dot(N, V), 1e-3);
    vec3 R = reflect(-V, N);
    vec3 col = vec3(0.0);
    if (u_gem == 1) {
        float f0 = pow((u_ior - 1.0) / (u_ior + 1.0), 2.0);
        float F = f0 + (1.0 - f0) * pow(1.0 - NoV, 5.0);
        vec3 refl = gem_env(R, u_rough * u_lod_max);
        // light leaving through this facet entered elsewhere and bounced off the back facets:
        // refract, bounce off a pseudo-random facet, with a little dispersion per channel
        vec3 h = fract(sin(vec3(dot(N, vec3(12.9898, 78.233, 37.719)), dot(N, vec3(39.346, 11.135, 83.155)),
                                dot(N, vec3(73.156, 52.235, 9.151)))) * 43758.5453) * 2.0 - 1.0;
        vec3 B = normalize(N + 0.45 * h);
        vec3 body;
        for (int c = 0; c < 3; c++) {
            vec3 T = refract(-V, N, 1.0 / (u_ior + 0.06 * float(c - 1)));
            body[c] = gem_env(reflect(T, B), u_rough * u_lod_max)[c];
        }
        col = mix(body * u_base, refl, F);
        for (int i = 0; i < 3; i++) {                // sparkle
            float s = pow(max(dot(R, u_ldir[i]), 0.0), 160.0);
            col += u_lcol[i] * s * 5.0 * mix(vec3(1.0), u_base, 0.5);
        }
    } else {
        float a = max(u_rough * u_rough, 0.004);
        vec3 f0 = mix(vec3(0.04), u_base, u_metallic);
        vec2 ab = env_brdf(NoV, u_rough);
        col = env(R, u_rough * u_lod_max) * (f0 * ab.x + ab.y);
        col += (1.0 - u_metallic) * u_base * env(N, u_lod_max);
        for (int i = 0; i < 3; i++) {
            vec3 L = u_ldir[i];
            float NoL = dot(N, L);
            if (NoL <= 0.0) continue;
            vec3 H = normalize(L + V);
            float NoH = max(dot(N, H), 0.0);
            float VoH = max(dot(V, H), 0.0);
            vec3 F = f0 + (1.0 - f0) * pow(1.0 - VoH, 5.0);
            vec3 spec = d_ggx(NoH, a) * vis_smith(NoV, NoL, a) * F;
            vec3 kd = (1.0 - F) * (1.0 - u_metallic) * u_base / PI;
            col += (kd + spec) * u_lcol[i] * NoL;
        }
    }
    col = pow(aces(col * u_exposure), vec3(1.0 / 2.2));
    f_color = vec4(col, 1.0);
}
"""

OCC_VS = """
#version 330
uniform vec4 u_roi;
uniform vec2 u_depth;
in vec3 in_pos;
in float in_end;
in vec3 in_a;
in vec3 in_b;
in float in_r;
void main() {
    vec3 ax = in_b - in_a;
    float len = length(ax);
    vec3 z = len > 1e-6 ? ax / len : vec3(0.0, 0.0, 1.0);
    vec3 ref = abs(z.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    vec3 x = normalize(cross(z, ref));
    vec3 y = cross(z, x);
    vec3 p = mix(in_a, in_b, in_end) + in_r * (in_pos.x * x + in_pos.y * y + in_pos.z * z);
    gl_Position = vec4(2.0 * (p.x - u_roi.x) / u_roi.z - 1.0, 2.0 * (p.y - u_roi.y) / u_roi.w - 1.0,
                       (p.z - u_depth.x) / u_depth.y, 1.0);
}
"""

OCC_FS = """
#version 330
out vec4 f_color;
void main() { f_color = vec4(0.0); }
"""


@dataclasses.dataclass
class RingJob:
    model: object                 # ring_model.RingModel
    centre: np.ndarray            # (3,) px, z away from the camera
    axis: np.ndarray              # (3,) unit: along the finger
    up: np.ndarray                # (3,) unit, perpendicular to axis: back of the finger
    scale: float                  # ring inner radius, px
    finger_radius: float          # px
    occluders: np.ndarray = None  # (k, 7): a xyz, b xyz, radius - other bones that can hide the ring
    alpha: float = 1.0
    velocity: tuple = (0.0, 0.0)  # motion blur: the ring's smear during the exposure, px (x, y)
    metal: str = None             # metal colour preset for the metal parts (None: as modelled)
    shadow: bool = True


def studio_environment(width=512, height=256):
    """Equirectangular HDR studio (linear RGB float32, row 0 = straight up): bright soft boxes
    above and to the sides, a light ceiling, a darker floor. u = 0.5 looks back at the camera."""
    v = (np.arange(height) + 0.5) / height
    u = (np.arange(width) + 0.5) / width
    theta = v[:, None] * math.pi                     # 0 = up
    phi = (u[None, :] - 0.5) * 2 * math.pi           # 0 = toward the camera
    up = np.cos(theta) * np.ones_like(phi)
    sky = np.array([0.95, 0.96, 1.0])
    horizon = np.array([0.55, 0.55, 0.56])
    floor = np.array([0.10, 0.10, 0.11])
    t_up = np.clip(up, 0, 1)[..., None] ** 0.6
    t_dn = np.clip(-up, 0, 1)[..., None] ** 0.35
    env = np.where(up[..., None] >= 0, horizon + (sky - horizon) * t_up, horizon + (floor - horizon) * t_dn)
    # darker behind the ring (away from the camera)
    env *= (0.55 + 0.45 * (0.5 + 0.5 * np.cos(phi)))[..., None]

    def box(phi0, phi1, th0, th1, power, colour=(1.0, 1.0, 1.0)):
        dphi = np.angle(np.exp(1j * (phi - 0.5 * (phi0 + phi1))))
        half = 0.5 * (phi1 - phi0)
        inside = (np.abs(dphi) < half) & (theta > th0) & (theta < th1)
        return inside[..., None] * power * np.array(colour)

    deg = math.pi / 180
    env = env + box(-50 * deg, 50 * deg, 12 * deg, 42 * deg, 5.0)                       # overhead soft box
    env = env + box(-95 * deg, -72 * deg, 45 * deg, 115 * deg, 7.0, (1.0, 0.97, 0.92))  # left strip
    env = env + box(72 * deg, 95 * deg, 45 * deg, 115 * deg, 6.0, (0.92, 0.96, 1.0))    # right strip
    env = env + box(-30 * deg, -18 * deg, 58 * deg, 70 * deg, 16.0)                     # small key glint
    env = env + box(150 * deg, 210 * deg, 30 * deg, 70 * deg, 2.5)                      # behind, for the rim
    env = cv.GaussianBlur(env.astype(np.float32), (0, 0), 1.2)
    return env.astype(np.float32)


def capsule_mesh(n_lon=16, n_lat=6):
    """Unit capsule as (vertices (n, 4): x, y, z, end) and triangle indices: a sphere split at the
    equator, the upper half at end 1, the lower half at end 0."""
    rings = [(math.pi / 2 * i / n_lat, 1.0) for i in range(n_lat + 1)]
    rings += [(math.pi / 2 + math.pi / 2 * i / n_lat, 0.0) for i in range(n_lat + 1)]
    verts = []
    for th, end in rings:
        for j in range(n_lon):
            ph = 2 * math.pi * j / n_lon
            verts.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th), end))
    idx = []
    for r in range(len(rings) - 1):
        for j in range(n_lon):
            a, b = r * n_lon + j, r * n_lon + (j + 1) % n_lon
            c, d = a + n_lon, b + n_lon
            idx += [(a, c, b), (b, c, d)]
    return np.array(verts, np.float32), np.array(idx, np.uint32)


def _line_kernel(vx, vy):
    """Normalised motion-blur kernel along (vx, vy) px."""
    length = math.hypot(vx, vy)
    size = int(math.ceil(length)) | 1
    k = np.zeros((size + 2, size + 2), np.float32)
    c = (size + 1) / 2
    dx, dy = 0.5 * vx, 0.5 * vy
    cv.line(k, (int(round((c - dx) * 8)), int(round((c - dy) * 8))),
            (int(round((c + dx) * 8)), int(round((c + dy) * 8))), 1.0, 1, cv.LINE_AA, 3)
    s = k.sum()
    return k / s if s > 0 else None


class _Worker:
    """A thread that runs submitted callables in order (it owns the GL context)."""

    def __init__(self, name):
        self.q = queue.Queue()
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            fn, args, fut = item
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn(*args))
                except BaseException as e:  # noqa: BLE001 - handed to the caller
                    fut.set_exception(e)

    def call(self, fn, *args):
        fut = concurrent.futures.Future()
        self.q.put((fn, args, fut))
        return fut.result()

    def stop(self):
        self.q.put(None)


class RingRenderer:
    """Off-screen renderer for ring models; safe to call from any thread."""

    def __init__(self):
        self._worker = _Worker("ring-render")
        self._worker.call(self._init)

    # ------------------------------------------------------------------ GL thread
    def _init(self):
        import moderngl
        try:
            self.ctx = moderngl.create_standalone_context(require=330)
        except Exception as e:
            raise RuntimeError(f"OpenGL 3.3 is not available: {e}") from e
        ctx = self.ctx
        self.gl_info = f"{ctx.info.get('GL_RENDERER', '?')} / OpenGL {ctx.info.get('GL_VERSION', '?')}"
        self.samples = max(0, min(MSAA, ctx.max_samples))
        self.prog = ctx.program(vertex_shader=RING_VS, fragment_shader=RING_FS)
        self.occ_prog = ctx.program(vertex_shader=OCC_VS, fragment_shader=OCC_FS)
        env = studio_environment()
        self.env = ctx.texture((env.shape[1], env.shape[0]), 3, env.tobytes(), dtype="f4")
        self.env.build_mipmaps()
        self.env.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.env.repeat_x, self.env.repeat_y = True, False
        self.lod_max = float(math.floor(math.log2(max(env.shape[:2]))))
        cv_, ci = capsule_mesh()
        self.cap_vbo = ctx.buffer(cv_.tobytes())
        self.cap_ibo = ctx.buffer(ci.tobytes())
        self.inst_buf = ctx.buffer(reserve=7 * 4 * 64, dynamic=True)
        self.inst_cap = 64
        self._make_occ_vao()
        self.models = {}           # model key -> [(vao, part)]
        self.fbo_size = (0, 0)
        self.fbo = self.resolve = None
        ldir = np.array([np.array(d) / np.linalg.norm(d) for d, _ in LIGHTS], np.float32)
        lcol = np.array([c for _, c in LIGHTS], np.float32)
        self.prog["u_ldir"].write(ldir.tobytes())
        self.prog["u_lcol"].write(lcol.tobytes())
        self.prog["u_lod_max"].value = self.lod_max
        self.prog["u_env"].value = 0

    def _make_occ_vao(self):
        self.occ_vao = self.ctx.vertex_array(self.occ_prog, [(self.cap_vbo, "3f 1f", "in_pos", "in_end"),
                                                             (self.inst_buf, "3f 3f 1f/i", "in_a", "in_b", "in_r")],
                                             index_buffer=self.cap_ibo)

    def _ensure_fbo(self, w, h):
        if w <= self.fbo_size[0] and h <= self.fbo_size[1]:
            return
        W = max(int(math.ceil(w / 128)) * 128, self.fbo_size[0])
        H = max(int(math.ceil(h / 128)) * 128, self.fbo_size[1])
        for f in (self.fbo, self.resolve):
            if f is not None:
                for a in f.color_attachments:
                    a.release()
                if f.depth_attachment is not None:
                    f.depth_attachment.release()
                f.release()
        ctx = self.ctx
        self.fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((W, H), 4, samples=self.samples)],
                                   depth_attachment=ctx.depth_renderbuffer((W, H), samples=self.samples))
        self.resolve = ctx.framebuffer(color_attachments=[ctx.renderbuffer((W, H), 4)])
        self.fbo_size = (W, H)

    def _model_vaos(self, model):
        vaos = self.models.get(model.key)
        if vaos is None:
            vaos = []
            for part in model.parts:
                data = np.hstack([part.positions, part.normals]).astype(np.float32)
                vbo = self.ctx.buffer(data.tobytes())
                ibo = self.ctx.buffer(np.ascontiguousarray(part.indices, np.uint32).tobytes())
                vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "in_pos", "in_normal")], index_buffer=ibo,
                                            index_element_size=4)
                vaos.append((vao, part))
            self.models[model.key] = vaos
        return vaos

    def _draw(self, roi, job, exposure, tint, bg=None):
        """Render one ring into the ROI (x0, y0, w, h); returns premultiplied RGBA uint8 (h, w, 4)."""
        x0, y0, w, h = roi
        self._ensure_fbo(w, h)
        ctx, fbo = self.ctx, self.fbo
        fbo.use()
        ctx.viewport = (0, 0, w, h)
        ctx.scissor = (0, 0, w, h)
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(self.ctx.DEPTH_TEST)
        ctx.disable(self.ctx.CULL_FACE | self.ctx.BLEND)
        reach = job.scale * job.model.extent
        depth = (float(job.centre[2]), float(max(60.0 * reach, 100.0)))
        # occluders: depth only
        occ = [np.r_[job.centre - 1.6 * reach * job.axis, job.centre + 1.6 * reach * job.axis,
                     min(job.finger_radius, 0.98 * job.scale)]]
        if job.occluders is not None and len(job.occluders):
            occ += list(np.asarray(job.occluders, np.float64))
        occ = np.asarray(occ, np.float32)
        if len(occ) > self.inst_cap:
            self.inst_buf.release()
            self.inst_cap = int(2 ** math.ceil(math.log2(len(occ))))
            self.inst_buf = ctx.buffer(reserve=7 * 4 * self.inst_cap, dynamic=True)
            self._make_occ_vao()
        self.inst_buf.write(occ.tobytes())
        self.occ_prog["u_roi"].value = (x0, y0, w, h)
        self.occ_prog["u_depth"].value = depth
        fbo.color_mask = (False, False, False, False)
        self.occ_vao.render(instances=len(occ))
        fbo.color_mask = (True, True, True, True)
        # the ring
        x_axis = np.cross(job.up, job.axis)
        rot = np.column_stack([x_axis, job.up, job.axis]).astype(np.float32)   # ring space -> image
        p = self.prog
        p["u_rot"].write(rot.T.copy().tobytes())
        p["u_scale"].value = float(job.scale)
        p["u_centre"].value = tuple(float(c) for c in job.centre)
        p["u_roi"].value = (x0, y0, w, h)
        p["u_depth"].value = depth
        p["u_exposure"].value = float(exposure)
        p["u_tint"].value = tuple(float(c) for c in tint)
        self.env.use(0)
        override = METALS.get(job.metal) if job.metal else None
        for vao, part in self._model_vaos(job.model):
            base = part.base_color
            if override is not None and part.kind == "metal":
                base = override
            p["u_base"].value = tuple(float(c) for c in base)
            p["u_metallic"].value = float(part.metallic)
            p["u_rough"].value = float(part.roughness)
            p["u_gem"].value = 1 if part.kind == "gem" else 0
            p["u_ior"].value = 2.42 if "diamond" in part.name.lower() and part.base_color.min() > 0.9 else 1.9
            vao.render()
        ctx.copy_framebuffer(self.resolve, fbo)
        data = self.resolve.read(viewport=(0, 0, w, h), components=4, alignment=1)
        return np.frombuffer(data, np.uint8).reshape(h, w, 4)

    def _render(self, frame, jobs):
        H, W = frame.shape[:2]
        for job in jobs:
            if job.alpha < 0.02 or job.scale < 2:
                continue
            reach = job.scale * job.model.extent
            blur = min(math.hypot(*job.velocity), 40.0)
            margin = reach * 1.08 + blur + 0.6 * job.finger_radius + 4
            x0, y0 = int(math.floor(job.centre[0] - margin)), int(math.floor(job.centre[1] - margin))
            x1, y1 = int(math.ceil(job.centre[0] + margin)), int(math.ceil(job.centre[1] + margin))
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            roi_img = frame[y0:y1, x0:x1]
            exposure, tint = scene_light(roi_img)
            rgba = self._draw((x0, y0, x1 - x0, y1 - y0), job, exposure, tint)
            composite(roi_img, rgba, job, (x0, y0), blur)

    def _thumbnail(self, model, size, metal):
        s = size
        job = RingJob(model=model, centre=np.array([s / 2, s * 0.53, 0.0]),
                      axis=np.array([0.62, -0.30, 0.72]) / np.linalg.norm([0.62, -0.30, 0.72]),
                      up=np.zeros(3), scale=0.40 * s / model.extent, finger_radius=0.0, metal=metal, shadow=False)
        up = np.array([0.0, -1.0, -0.15])
        up -= (up @ job.axis) * job.axis
        job.up = up / np.linalg.norm(up)
        rgba = self._draw((0, 0, s, s), job, 1.0, (1.0, 1.0, 1.0))
        g = np.linspace(255, 226, s, dtype=np.float32)[:, None, None] * np.ones((1, s, 3), np.float32)
        a = rgba[..., 3:4].astype(np.float32) / 255
        out = g * (1 - a) + rgba[..., 2::-1].astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _close(self):
        self.ctx.release()

    # ------------------------------------------------------------------ public
    def render(self, frame, jobs):
        """Draw the rings in `jobs` onto `frame` (BGR uint8, in place)."""
        if jobs:
            self._worker.call(self._render, frame, jobs)

    def thumbnail(self, model, size=256, metal=None):
        """A product shot of the model (BGR uint8, size x size)."""
        return self._worker.call(self._thumbnail, model, size, metal)

    def preload(self, model):
        self._worker.call(self._model_vaos, model)

    @property
    def info(self):
        return self.gl_info

    def close(self):
        try:
            self._worker.call(self._close)
        finally:
            self._worker.stop()


def scene_light(roi_bgr):
    """Exposure and colour tint that make the ring match the camera frame around it."""
    small = cv.resize(roi_bgr, (16, 16), interpolation=cv.INTER_AREA).reshape(-1, 3).astype(np.float32) / 255
    lin = (small ** 2.2).mean(0)[::-1]                 # linear RGB
    lum = float(lin @ np.array([0.2126, 0.7152, 0.0722]))
    exposure = float(np.clip((lum / 0.20) ** 0.5, 0.55, 1.35))
    tint = lin / max(float(lin.mean()), 1e-4)
    tint = 0.7 + 0.3 * np.clip(tint, 0.6, 1.6)
    return exposure, tint / tint.mean()


def composite(roi, rgba, job, origin, blur_len):
    """Blend the rendered ring (premultiplied RGBA) into the frame ROI (BGR, in place), with the
    contact shadow on the finger and motion blur. Works on the ring's bounding box only, with
    OpenCV's vectorised operations (numpy float maths on the whole square costs ~10 ms)."""
    if blur_len >= 1.5:
        v = np.asarray(job.velocity, np.float64)
        k = _line_kernel(*(v / max(np.linalg.norm(v), 1e-6) * blur_len))
        if k is not None:
            rgba = cv.filter2D(rgba, -1, k, borderType=cv.BORDER_CONSTANT)
    bx, by, bw, bh = cv.boundingRect(np.ascontiguousarray(rgba[..., 3]))
    if bw == 0 or bh == 0:
        return
    h, w = rgba.shape[:2]
    shadow = job.shadow and job.finger_radius > 2 and np.linalg.norm(job.axis[:2]) > 1e-3
    sigma = max(1.0, 0.16 * job.finger_radius)
    m = int(math.ceil(3 * sigma)) + 2 if shadow else 1
    x0, y0, x1, y1 = max(bx - m, 0), max(by - m, 0), min(bx + bw + m, w), min(by + bh + m, h)
    sub = np.ascontiguousarray(rgba[y0:y1, x0:x1])
    dst = roi[y0:y1, x0:x1]
    a = sub[..., 3].astype(np.float32) * (1.0 / 255)
    keep = 1.0 - a * job.alpha                       # how much of the frame shows through
    if shadow:
        # soft shadow on the skin right next to the band (inside the finger's outline)
        c2 = job.centre[:2] - np.asarray(origin, np.float64) - (x0, y0)
        d2 = job.axis[:2] / np.linalg.norm(job.axis[:2])
        n = np.array([-d2[1], d2[0]])
        reach = (job.model.half_width * job.scale + job.finger_radius) * 1.2
        r = job.finger_radius * 0.97
        poly = np.array([c2 + s1 * reach * d2 + s2 * r * n for s1, s2 in ((-1, -1), (-1, 1), (1, 1), (1, -1))])
        mask = np.zeros(a.shape, np.float32)
        cv.fillConvexPoly(mask, np.round(poly * 8).astype(np.int32), 1.0, cv.LINE_AA, 3)
        spread = cv.GaussianBlur(a, (0, 0), sigma)
        shade = cv.min(spread * 1.5, 1.0) * mask * (1.0 - a) * (0.42 * job.alpha)
        keep *= 1.0 - shade
    bgr = cv.cvtColor(sub, cv.COLOR_RGBA2BGR)
    out = cv.multiply(dst, cv.merge([keep, keep, keep]), dtype=cv.CV_32F)
    out = cv.scaleAdd(bgr.astype(np.float32), float(job.alpha), out)
    dst[:] = cv.convertScaleAbs(out)
