"""Target types and colours (BRIEF: task markers with colour/shape identity, people/victims; REALITY §1).

Every number is a row in docs/SOURCES.md (world.catalog.*). Identity = (shape, colour, warm); the picture is scored
on shape and colour (class-aware HOTA), and warm is evidence for shape PERSON.
"""
from __future__ import annotations

import numpy as np

SHAPES = ["ball", "tall_marker", "can", "person", "debris", "panel", "vehicle"]
BALL, TALL, CAN, PERSON, DEBRIS, PANEL, VEHICLE = range(len(SHAPES))
N_SHAPE = len(SHAPES)

COLOURS = ["red", "green", "yellow", "black", "white", "orange", "blue"]
RED, GREEN, YELLOW, BLACK, WHITE, ORANGE, BLUE = range(len(COLOURS))
N_COLOUR = len(COLOURS)

# diffuse reflectance per band (R, G, B) of painted/plastic surfaces; rho_nir at 905 nm
RHO = np.array([
    [0.60, 0.08, 0.06],   # red
    [0.08, 0.40, 0.15],   # green
    [0.70, 0.60, 0.08],   # yellow
    [0.04, 0.04, 0.04],   # black
    [0.80, 0.80, 0.78],   # white
    [0.75, 0.30, 0.05],   # orange
    [0.06, 0.15, 0.50],   # blue
], dtype=np.float32)
RHO_NIR = np.array([0.55, 0.45, 0.60, 0.08, 0.80, 0.60, 0.40], dtype=np.float32)

# shape -> width (m), height (m), target strength (dB re 1 m^2), dT (K), warm
SHAPE_PHYS = {
    BALL:    dict(width=0.45, height=0.45, ts_db=-19.0, dT_K=0.5, warm=0),
    TALL:    dict(width=0.40, height=1.00, ts_db=-14.0, dT_K=0.5, warm=0),
    CAN:     dict(width=0.50, height=1.00, ts_db=-12.0, dT_K=0.3, warm=0),
    PERSON:  dict(width=0.45, height=0.30, ts_db=-16.5, dT_K=8.0, warm=1),   # head+shoulders above water (ASV)
    DEBRIS:  dict(width=0.60, height=0.30, ts_db=-20.0, dT_K=0.5, warm=0),
    PANEL:   dict(width=0.90, height=0.90, ts_db=-10.0, dT_K=0.3, warm=0),
    VEHICLE: dict(width=0.60, height=0.40, ts_db=-12.0, dT_K=3.0, warm=0),
}
DIVER_HEIGHT = 0.5       # m, a horizontal diver's vertical extent underwater (ROV worlds)


def phys_row(shape: int, colour: int, retro: float = 0.0, height=None):
    s = SHAPE_PHYS[shape]
    return dict(width=s["width"], height=s["height"] if height is None else height, rho=RHO[colour],
                rho_nir=RHO_NIR[colour], retro=retro, ts_db=s["ts_db"], dT_K=s["dT_K"], shape=shape,
                colour=colour, warm=s["warm"])
