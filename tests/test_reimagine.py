"""AI reimagining helpers that don't need the model weights."""

import numpy as np

from pipeline.video_style.reimagine import Reimaginer, ReimagineStyle


def test_prompt_includes_scene_and_fits_clip():
    st = ReimagineStyle(scene="a dark grey house, a palm tree, a black SUV")
    assert "dark grey house" in st.text and "toy brick" in st.text
    assert len(st.text.split()) < 60          # CLIP reads ~77 tokens; leave room for the scene


def test_previous_frame_is_carried_along_the_motion():
    """The styled frame follows the real camera motion (here: a 6 px pan to the left)."""
    rng = np.random.default_rng(0)
    base = (rng.random((96, 160)) * 255).astype(np.uint8)
    base = np.kron(base[::4, ::4], np.ones((4, 4), np.uint8))[:96, :160]   # trackable texture
    prev_src = base
    cur_src = np.roll(base, -6, axis=1)
    styled = np.stack([base, 255 - base, base // 2], -1)

    r = Reimaginer.__new__(Reimaginer)      # skip model loading
    r.prev_out, r.prev_src = styled, prev_src
    warped, valid = r._warp_prev(cur_src)
    expect = np.roll(styled, -6, axis=1)
    inner = (slice(10, 86), slice(10, 140))
    good = valid[inner] > 0.5
    assert good.mean() > 0.8
    err = np.abs(warped[inner].astype(int) - expect[inner].astype(int))[good].mean()
    assert err < 12


def test_anchor_colors_pulls_colour_not_detail():
    from pipeline.video_style.reimagine import anchor_colors

    ref = np.zeros((64, 64, 3), np.uint8)
    ref[:] = (40, 160, 40)                              # green lawn
    img = np.full((64, 64, 3), 110, np.uint8)           # drifted to grey
    img[::8] = 200                                      # with brick-line detail
    out = anchor_colors(img, ref, 1.0)
    assert out[..., 1].mean() > out[..., 0].mean() + 30   # green again
    assert out[::8, :, 1].mean() > out[4::8, :, 1].mean()  # detail lines kept
