"""Model curves for Fig. 2 (b)-(e) from the tagged code (group B). Same geometry as the study's own checks:
  sonar: tests/phys/test_sonar_uatd.py (_ball_caps: ball TS -19 dB, fresh water, P_fa 1e-5, Gemini 720is range 25 m and
         Oculus M750d HF for the 1200 kHz band) on a dense range grid;
  camera: the ASV camera's focal length in pixels (cycles on a 0.45 m ball -> range).
    systemd-run --user --scope -p MemoryMax=6G env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu \
        ~/lumen/.venv/bin/python papers/lumen_v1/viz/extract_checks.py
-> /data/lumen/paper_viz/ranges/checks.json
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
SRC = os.environ.get("LUMEN_SRC", "/data/lumen/paper_viz/srcB")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, "tests", "phys"))

import numpy as np  # noqa: E402

import test_sonar_uatd as T  # noqa: E402  (the study's own check geometry)
from lumen.phys import camera as cam  # noqa: E402


def main():
    out = {"source": "git tag paper-method-v1-code (exported copy)"}
    r = np.round(np.linspace(2.0, 10.0, 81), 3)
    son = {}
    for f in ("720k", "1200k"):
        caps = T._ball_caps(T.SPECS_25[f](p_fa=1e-5), [float(x) for x in r])
        son[f] = dict(r=r.tolist(), p_det=[float(c.p_det) for c in caps],
                      sbr_db=[float(10 * np.log10(float(c.snr))) for c in caps],
                      uatd=T.BALL_UATD[f])
    out["sonar_ball"] = son
    out["asv_cam_f_px"] = float(cam.ASV_BFS31S4C.f_px_air)
    json.dump(out, open("/data/lumen/paper_viz/ranges/checks.json", "w"), indent=1)
    print("wrote checks.json", out["asv_cam_f_px"])


if __name__ == "__main__":
    main()
