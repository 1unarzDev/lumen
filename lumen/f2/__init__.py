"""F2 tier: Mitsuba 3 volumetric reference renders on F0-identical geometry (P3 gate, GATE-F2).

Modules: scene (scene builder), render (adaptive render -> radiances), f0ref (F0 on the same geometry),
cells (scene/config sampling), metrics (Kendall tau, key contrasts), runner (CLI: plan / run / pilot / analyze),
validate (inverse-square, Beer-Lambert and single-scatter checks of the Mitsuba setup).
"""
