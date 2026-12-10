"""Mitsuba 3 scene builder on F0-identical geometry.

Conventions (match lumen.photometry.f0): everything lies in the plane z = 0. Camera at the origin looking along +x;
the target centre is at (r, 0, 0). A light is (x, y, aim, theta, flux): position (m), in-plane aim angle (rad),
beam half-angle theta (rad, half power at theta), flux in lumens. Its radiant intensity is
I(psi) = I0 exp(-ln2 (psi/theta)^2), I0 = flux / Omega(theta) (f0.make_lights). Units are F0's photometric units
(cd, cd/m^2), so a rendered pixel value is radiance in cd/m^2 and k_cam applies unchanged.

The beam profile is put on a Mitsuba `spot` emitter as a projected texture (u = 1/2 + x/(2 z tan c)); a spot cannot
emit beyond 90 deg, so beams with 3.2 theta > 89.5 deg get a second, backward spot carrying f((pi - psi')/theta). The
1 deg band at 89.5-90.5 deg is not emitted (flux share reported by `beam_truncation`).

Target: square Lambertian panel of side `size`, facing the light (F0 c_inc = 1: "target facet faces the light") or the
camera. Optional retroreflective lobe (F0's BRDF: rho/pi (1 + G exp(-(alpha/cone)^2))) through a Python BSDF.
Medium: homogeneous box around everything (half-extent `box_tau` optical depths beyond camera and target), HG phase or
the two-term HG of F0's fog back lobe via `blendphase`. Optional occluder wall and floor (interreflection).
"""
from __future__ import annotations

import math

import numpy as np

LN2 = math.log(2.0)
_MI = None


def mi_init(variant: str | None = None, threads: int = 4):
    """Import mitsuba once, set the variant (env LUMEN_F2_VARIANT, default llvm_ad_mono; falls back to scalar_rgb
    when libLLVM is missing) and cap the worker threads."""
    global _MI
    if _MI is None:
        import os

        import drjit as dr
        import mitsuba as mi
        variant = variant or os.environ.get("LUMEN_F2_VARIANT", "llvm_ad_mono")
        try:
            mi.set_variant(variant)
        except Exception as e:
            # A silent scalar_rgb fallback is what stalled lumen-f2gate-2 (10-50x slower, 0/34 jobs in 66 min):
            # fail loudly unless the fallback is asked for explicitly.
            if os.environ.get("LUMEN_F2_ALLOW_SCALAR") != "1":
                raise RuntimeError(f"mitsuba variant {variant} unavailable ({e}); libLLVM missing? "
                                   "set LUMEN_F2_ALLOW_SCALAR=1 to accept scalar_rgb") from e
            mi.set_variant("scalar_rgb")
        dr.set_thread_count(int(threads))
        mi.set_log_level(mi.LogLevel.Error)
        _register_retro(mi)
        _MI = mi
    return _MI


# --------------------------------------------------------------------------------------------- beam profile
def beam_f(u):
    return np.exp(-LN2 * np.asarray(u) ** 2)


def beam_omega(theta: float, n: int = 40001) -> float:
    psi = np.linspace(0.0, math.pi, n)
    return float(2 * math.pi * np.trapezoid(beam_f(psi / theta) * np.sin(psi), psi))


def beam_cutoffs(theta: float):
    """(forward cutoff deg, backward cutoff deg or None)."""
    cf = min(math.degrees(3.2 * theta), 89.5)
    cb = 89.5 if math.degrees(3.2 * theta) > 89.5 else None
    return cf, cb


def beam_truncation(theta: float) -> float:
    """Share of the F0 beam flux the F2 emitter(s) do not emit."""
    cf, cb = beam_cutoffs(theta)
    psi = np.linspace(0.0, math.pi, 40001)
    w = beam_f(psi / theta) * np.sin(psi)
    keep = psi <= math.radians(cf)
    if cb is not None:
        keep |= psi >= math.pi - math.radians(cb)
    return float(1.0 - np.trapezoid(w * keep, psi) / np.trapezoid(w, psi))


def beam_texture(theta: float, cutoff_deg: float, backward: bool = False, n: int = 1024) -> np.ndarray:
    """Texture over the spot's projection square: value f(psi/theta) at the direction of each texel centre."""
    t = math.tan(math.radians(cutoff_deg))
    c = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    tx, ty = np.meshgrid(c * t, c * t)
    psi = np.arctan(np.hypot(tx, ty))
    if backward:
        psi = math.pi - psi
    return beam_f(psi / theta).astype(np.float32)[..., None]


# --------------------------------------------------------------------------------------------- retro BSDF
def _register_retro(mi):
    import drjit as dr

    class F2Retro(mi.BSDF):
        """rho/pi (1 + G exp(-(alpha/cone)^2)), alpha = angle between wi and wo (F0 target BRDF)."""

        def __init__(self, props):
            mi.BSDF.__init__(self, props)
            self.rho = mi.Float(props.get("rho", 0.15))
            self.gain = mi.Float(props.get("gain", 100.0))
            self.cone = mi.Float(props.get("cone", math.radians(1.0)))
            self.m_components = [mi.BSDFFlags.DiffuseReflection | mi.BSDFFlags.FrontSide]
            self.m_flags = self.m_components[0]

        def _f(self, wi, wo):
            ca = dr.clip(dr.dot(wi, wo), -1.0, 1.0)
            al = dr.acos(ca)
            return self.rho * dr.inv_pi * (1.0 + self.gain * dr.exp(-dr.square(al / self.cone)))

        def sample(self, ctx, si, sample1, sample2, active=True):
            wo = mi.warp.square_to_cosine_hemisphere(sample2)
            pdf = mi.warp.square_to_cosine_hemisphere_pdf(wo)
            ok = active & (mi.Frame3f.cos_theta(si.wi) > 0) & (pdf > 0)
            bs = dr.zeros(mi.BSDFSample3f)
            bs.wo = wo
            bs.pdf = dr.select(ok, pdf, 0.0)
            bs.eta = 1.0
            bs.sampled_type = mi.UInt32(+mi.BSDFFlags.DiffuseReflection)
            bs.sampled_component = mi.UInt32(0)
            val = self._f(si.wi, wo) * mi.Frame3f.cos_theta(wo) / dr.maximum(pdf, 1e-12)
            return bs, dr.select(ok, mi.Spectrum(val), mi.Spectrum(0.0))

        def eval(self, ctx, si, wo, active=True):
            ok = active & (mi.Frame3f.cos_theta(si.wi) > 0) & (mi.Frame3f.cos_theta(wo) > 0)
            val = self._f(si.wi, wo) * mi.Frame3f.cos_theta(wo)
            return dr.select(ok, mi.Spectrum(val), mi.Spectrum(0.0))

        def pdf(self, ctx, si, wo, active=True):
            ok = active & (mi.Frame3f.cos_theta(si.wi) > 0) & (mi.Frame3f.cos_theta(wo) > 0)
            return dr.select(ok, mi.warp.square_to_cosine_hemisphere_pdf(wo), 0.0)

        def eval_pdf(self, ctx, si, wo, active=True):
            return self.eval(ctx, si, wo, active), self.pdf(ctx, si, wo, active)

        def traverse(self, callback):
            pass

        def to_string(self):
            return "F2Retro"

    mi.register_bsdf("f2retro", lambda props: F2Retro(props))


# --------------------------------------------------------------------------------------------- scene
def _T():
    return _MI.ScalarTransform4f()


def _look(origin, target, up=(0.0, 0.0, 1.0)):
    return _T().look_at(origin=list(map(float, origin)), target=list(map(float, target)), up=list(up))


def target_normal(geom: dict) -> np.ndarray:
    """Unit normal of the target panel (in-plane)."""
    r = float(geom["r"])
    if geom.get("target_facing", "light") == "camera" or not geom["lights"]:
        return np.array([-1.0, 0.0, 0.0])
    # face the flux-weighted mean light direction
    acc = np.zeros(3)
    for L in geom["lights"]:
        d = np.array([L["x"] - r, L["y"], 0.0])
        acc += L["flux"] * d / np.linalg.norm(d)
    return acc / np.linalg.norm(acc)


def crop_width(geom: dict) -> float:
    """Projected width (m) at the target covered by the film: a small patch at the target centre,
    min(0.1 size, 0.05 r) on the panel, so the film mean matches F0's point evaluation at the target centre."""
    n = target_normal(geom)
    cosv = max(abs(n[0]), 0.15)          # cosine between panel normal and the camera direction (-x)
    return min(0.1 * float(geom["size"]), 0.05 * float(geom["r"])) * cosv


def spot_emitters(L: dict, z: float = 0.0, tex_n: int = 1024) -> dict:
    """F0 Gaussian beam of light L (x, y, aim, theta, flux) at height z as Mitsuba spot emitter(s): {'f': fwd[, 'b']}."""
    mi = _MI
    th = float(L["theta"])
    i0 = float(L["flux"]) / beam_omega(th)
    pos = np.array([L["x"], L["y"], float(z)])
    ax = np.array([math.cos(L["aim"]), math.sin(L["aim"]), 0.0])
    cf, cb = beam_cutoffs(th)
    out = {}
    for tag, cut, back in (("f", cf, False), ("b", cb, True)):
        if cut is None:
            continue
        tex = _beam_tex_cached(th, cut, back, tex_n)
        out[tag] = {"type": "spot", "cutoff_angle": cut, "beam_width": cut, "intensity": i0,
                    "texture": {"type": "bitmap", "bitmap": mi.Bitmap(tex), "raw": True,
                                "filter_type": "bilinear", "wrap_mode": "clamp"},
                    "to_world": _look(pos, pos + (-ax if back else ax))}
    return out


_TEX = {}


def _beam_tex_cached(th, cut, back, n):
    k = (round(th, 9), round(cut, 9), back, n)
    if k not in _TEX:
        _TEX[k] = beam_texture(th, cut, backward=back, n=n)
    return _TEX[k]


# --------------------------------------------------------------------------------------------- confined walls
def _runs(mask_1d):
    """(start, stop) of runs of True in a 1-D bool array."""
    m = np.concatenate([[False], np.asarray(mask_1d, bool), [False]])
    d = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(d[::2], d[1::2]))


def extrude_grid(occ: np.ndarray, h: float, z0: float, z1: float, floor: bool = True, ceil: bool = True):
    """Extrude a 2-D occupancy grid (cell (i, j) centre x = (j+.5)h, y = (i+.5)h, as lumen.world.grid) into
    vertical walls from z0 to z1: every occupied-cell face that borders a free cell becomes a quad (runs of faces
    along a row/column are merged). Optional floor (z0) and ceiling (z1) quads over the grid's bounding box.
    Returns (V (n, 3) float32, F (m, 3) uint32). Rendered with a two-sided BSDF, so face winding is irrelevant."""
    occ = np.asarray(occ, bool)
    ny, nx = occ.shape
    pad = np.pad(occ, 1, constant_values=True)
    V, F = [], []

    def quad(p0, p1):            # vertical quad from (x0,y0) to (x1,y1) in plane, z0..z1
        b = len(V)
        V.extend([(p0[0], p0[1], z0), (p1[0], p1[1], z0), (p1[0], p1[1], z1), (p0[0], p0[1], z1)])
        F.extend([(b, b + 1, b + 2), (b, b + 2, b + 3)])

    for i in range(ny + 1):                               # faces normal to y at y = i h (rows i-1 | i)
        for j0, j1 in _runs(pad[i, 1:-1] ^ pad[i + 1, 1:-1]):
            quad((j0 * h, i * h), (j1 * h, i * h))
    for j in range(nx + 1):                               # faces normal to x at x = j h (cols j-1 | j)
        for i0, i1 in _runs(pad[1:-1, j] ^ pad[1:-1, j + 1]):
            quad((j * h, i0 * h), (j * h, i1 * h))
    W, H = nx * h, ny * h
    for z, on in ((z0, floor), (z1, ceil)):
        if on:
            b = len(V)
            V.extend([(0, 0, z), (W, 0, z), (W, H, z), (0, H, z)])
            F.extend([(b, b + 1, b + 2), (b, b + 2, b + 3)])
    return np.asarray(V, np.float32), np.asarray(F, np.uint32)


def wall_mesh(name: str, V: np.ndarray, F: np.ndarray, rho: float):
    """Mitsuba mesh object (two-sided Lambertian, reflectance rho) from extrude_grid output."""
    mi = _MI
    import drjit as dr
    props = mi.Properties()
    props["bsdf"] = mi.load_dict({"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": {
        "type": "uniform", "value": float(rho)}}})
    m = mi.Mesh(name, int(len(V)), int(len(F)), props=props)
    p = mi.traverse(m)
    p["vertex_positions"] = dr.ravel(mi.Point3f(np.ascontiguousarray(V.T)))
    p["faces"] = dr.ravel(mi.Vector3u(np.ascontiguousarray(F.T)))
    p.update()
    return m


def build_scene(geom: dict, medium: dict | None, *, film: int = 16, max_depth: int = 128, rho=None,
                box_tau: float = 8.0, tex_n: int = 1024):
    """Return a Mitsuba scene dict. rho overrides geom['rho'] (0 gives the veil-only render)."""
    mi = _MI
    r = float(geom["r"])
    size = float(geom["size"])
    rho = float(geom["rho"] if rho is None else rho)
    W = crop_width(geom)
    fov = math.degrees(2.0 * math.atan(0.5 * W / r))
    d: dict = {"type": "scene"}
    d["integrator"] = {"type": "volpath", "max_depth": int(max_depth), "rr_depth": 1000}
    has_med = medium is not None and float(medium["sigma"]) > 0.0
    if has_med:
        s = float(medium["sigma"])
        g = float(medium["g"])
        bl = medium.get("back_lobe")
        if bl:
            phase = {"type": "blendphase", "weight": float(bl[0]),
                     "phase1": {"type": "hg", "g": g}, "phase2": {"type": "hg", "g": -float(bl[1])}}
        else:
            phase = {"type": "hg", "g": g}
        d["med"] = {"type": "homogeneous", "id": "med", "sigma_t": s, "albedo": float(medium["omega"]),
                    "phase": phase, "sample_emitters": True}
        Lpad = box_tau / s
        xs = [0.0, r] + [L["x"] for L in geom["lights"]]
        ys = [0.0] + [L["y"] for L in geom["lights"]]
        x0, x1 = min(xs) - Lpad, max(xs) + Lpad
        y0, y1 = min(ys) - Lpad, max(ys) + Lpad
        d["box"] = {"type": "cube", "bsdf": {"type": "null"}, "interior": {"type": "ref", "id": "med"},
                    "to_world": _T().translate([(x0 + x1) / 2, (y0 + y1) / 2, 0.0]).scale(
                        [(x1 - x0) / 2, (y1 - y0) / 2, Lpad])}
    sensor = {"type": "perspective", "fov": fov, "fov_axis": "x", "near_clip": 1e-3, "far_clip": 1e5,
              "to_world": _look((0, 0, 0), (r, 0, 0)),
              "film": {"type": "hdrfilm", "width": film, "height": film, "rfilter": {"type": "box"},
                       "pixel_format": "luminance"},
              "sampler": {"type": "independent", "sample_count": 16}}
    if has_med:
        sensor["medium"] = {"type": "ref", "id": "med"}
    d["sensor"] = sensor
    for k, L in enumerate(geom["lights"]):
        for tag, e in spot_emitters(L, tex_n=tex_n).items():
            if has_med:
                e["medium"] = {"type": "ref", "id": "med"}
            d[f"light{k}{tag}"] = e
    n = target_normal(geom)
    if geom.get("retro_gain", 0.0) > 0.0 and rho > 0.0:
        bsdf = {"type": "f2retro", "rho": rho, "gain": float(geom["retro_gain"]),
                "cone": math.radians(float(geom.get("retro_cone_deg", 1.0)))}
    else:
        bsdf = {"type": "diffuse", "reflectance": {"type": "uniform", "value": rho}}
    tpos = np.array([r, 0.0, 0.0])
    d["target"] = {"type": "rectangle", "bsdf": bsdf,
                   "to_world": _look(tpos, tpos + n).scale([size / 2, size / 2, 1.0])}
    occ = geom.get("occluder")
    if occ:
        # wall: centre (x, y), in-plane normal angle `nang`, width w, height h, reflectance rho
        c = np.array([occ["x"], occ["y"], 0.0])
        nn = np.array([math.cos(occ["nang"]), math.sin(occ["nang"]), 0.0])
        d["occluder"] = {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": {
            "type": "uniform", "value": float(occ.get("rho", 0.2))}},
            "to_world": _look(c, c + nn).scale([occ["w"] / 2, occ.get("h", 4.0) / 2, 1.0])}
    fl = geom.get("floor")
    if fl:
        ext = max(4.0 * r, 20.0)
        d["floor"] = {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": {
            "type": "uniform", "value": float(fl.get("rho", 0.2))}},
            "to_world": _T().translate([r / 2, 0.0, -float(fl["depth"])]).scale([ext, ext, 1.0])}
    return d


