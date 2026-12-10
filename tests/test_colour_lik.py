"""Illuminant-aware colour likelihood (pmb._colour_lik_illum; LUMEN_MODEL_OLD=colourlik restores the uniform law)."""
import jax.numpy as jnp
import numpy as np

from lumen.belief import pmb
from lumen.sense import colour as COL
from lumen.world import catalog as C

RED, ORANGE = C.COLOURS.index("red"), C.COLOURS.index("orange")


def _posterior(lik_fn, reports, p=0.5):
    post = jnp.full(C.N_COLOUR, 1.0 / C.N_COLOUR)
    for rep in reports:
        post = post * lik_fn(rep, p)
        post = post / post.sum()
    return np.asarray(post)


def test_lamp_lit_is_the_uniform_law():
    rep = jnp.array([[ORANGE]])
    p = jnp.array([[0.6]])
    old = pmb._attr_lik(p, rep, C.N_COLOUR, jnp.arange(C.N_COLOUR)[None] == rep)
    new = pmb._colour_lik_illum(p, rep, jnp.zeros(1), COL.ambient_rgb(COL.CCT_DEFAULT))
    np.testing.assert_allclose(np.asarray(new), np.asarray(old), rtol=1e-5, atol=1e-7)


def test_red_to_orange_stream_under_ambient_does_not_converge_on_orange():
    """A red target under ambient light, read with p_colour 0.5: the truth law reports red half the time and, when
    wrong, mostly orange (6 orange, 4 red here). The uniform law locks onto orange; the illuminant-aware law, which
    knows ambient-lit red errors go to orange, does not."""
    reports = [ORANGE, RED, ORANGE, ORANGE, RED, ORANGE, RED, ORANGE, ORANGE, RED]
    e = COL.ambient_rgb(COL.CCT_DEFAULT)

    def uni(rep, p):
        r = jnp.array([[rep]])
        return pmb._attr_lik(jnp.array([[p]]), r, C.N_COLOUR, jnp.arange(C.N_COLOUR)[None] == r)[0]

    def illum(rep, p):
        return pmb._colour_lik_illum(jnp.array([[p]]), jnp.array([[rep]]), jnp.ones(1), e)[0]

    p_uni = _posterior(uni, reports)
    p_ill = _posterior(illum, reports)
    assert p_uni[ORANGE] > 0.9                      # old law: converged on the wrong colour
    assert p_ill[ORANGE] < 0.5                      # new law: does not converge on orange
    assert p_ill[RED] > p_ill[ORANGE]               # and the true colour leads
    # a missing colour report changes nothing
    out = pmb._colour_lik_illum(jnp.array([[0.5]]), jnp.array([[-1]]), jnp.ones(1), e)
    np.testing.assert_allclose(np.asarray(out), 1.0)
