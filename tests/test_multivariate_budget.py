"""Tests for the fixed-budget multivariate path of Chronos2Embedding and MantisEmbedding."""

import pickle

import numpy as np
import pytest

from tscglue.features_tsfm import Chronos2Embedding, MantisEmbedding, select_channels
from tscglue.utils import read_array

MODELS = [
    pytest.param(Chronos2Embedding, 768, id="chronos2"),
    pytest.param(MantisEmbedding, 256, id="mantis"),
]
MAX_WIDTH = 16384
CONCAT_D = {Chronos2Embedding: 768, MantisEmbedding: 512}  # per channel and half, old path


def _differs(a, b):
    return a.shape != b.shape or not np.allclose(a, b)


def _X(n=3, c=1, t=48, seed=0):
    return np.random.default_rng(seed).standard_normal((n, c, t)).astype(np.float32)


# ----- (a) univariate stays as it is -----


@pytest.mark.parametrize("make,d", MODELS)
def test_univariate_unchanged(make, d):
    X = _X(c=1)
    default = make().transform(X)
    assert default.shape == (len(X), 2 * CONCAT_D[make])
    np.testing.assert_array_equal(default, make(multivariate="concat").transform(X))


@pytest.mark.parametrize("make,d", MODELS)
def test_univariate_with_mask_channel_keeps_old_path(make, d):
    """A series with NaNs gets a mask channel (C=2); it is still univariate data."""
    X = _X(c=1)
    X_mask = np.concatenate(
        [X, (np.random.default_rng(1).random(X.shape) > 0.5).astype(np.float32)], 1
    )
    old = make(multivariate="concat").transform(X_mask)
    np.testing.assert_array_equal(make(n_mask_channels=1).transform(X_mask), old)
    # without being told about the mask channel it is C=2 data and takes the new path
    assert _differs(make().transform(X_mask), old)


@pytest.mark.parametrize("make,d", MODELS)
def test_multivariate_with_mask_channel_takes_new_path(make, d):
    X = _X(c=3)
    mask = np.ones_like(X[:, :1])
    X_mask = np.concatenate([X, mask], 1)
    assert _differs(
        make(n_mask_channels=1).transform(X_mask), make(multivariate="concat").transform(X_mask)
    )


def test_chronos_concat_is_reg_token_of_pipeline():
    """The old path: [REG] token of every channel, then of every differenced channel."""
    torch = pytest.importorskip("torch")
    X = _X(n=2, c=2, t=32)
    t = Chronos2Embedding(multivariate="concat")
    pipe = t._get_pipeline()

    def reg(Z):
        with torch.inference_mode():
            emb, _ = pipe.embed([torch.from_numpy(z).float() for z in Z])
        return np.stack([e[0, -2].float().numpy() for e in emb])

    expected = np.hstack(
        [reg(X[:, 0]), reg(X[:, 1]), reg(np.diff(X[:, 0], axis=-1)), reg(np.diff(X[:, 1], axis=-1))]
    )
    np.testing.assert_allclose(t.transform(X), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("make,d", MODELS)
def test_concat_is_every_channel_on_its_own(make, d):
    X = _X(c=3)
    out = make(multivariate="concat").transform(X)
    cd = CONCAT_D[make]
    assert out.shape == (len(X), 3 * 2 * cd)
    first = make().transform(X[:, :1])  # C=1: [channel 0, diff of channel 0]
    np.testing.assert_allclose(out[:, :cd], first[:, :cd], rtol=1e-4, atol=1e-5)


# ----- (b) every case on its own -----


@pytest.mark.parametrize("make,d", MODELS)
@pytest.mark.parametrize("c", [70])
def test_cases_are_independent_above_the_channel_cap(make, d, c):
    X = _X(n=3, c=c, t=32)
    t = make()
    together = t.transform(X)
    for i in range(len(X)):
        np.testing.assert_allclose(t.transform(X[i : i + 1])[0], together[i], rtol=1e-3, atol=1e-4)


# ----- (c) width -----


@pytest.mark.parametrize("make,d", MODELS)
@pytest.mark.parametrize("c", [2, 64, 65, 300])
def test_width_within_budget(make, d, c):
    X = _X(n=2, c=c, t=32)
    out = make().transform(X)
    n_ch = len(select_channels(c))
    k = min(d, MAX_WIDTH // (2 * n_ch))
    assert out.shape == (2, 2 * n_ch * k)
    assert out.shape[1] <= MAX_WIDTH
    assert np.isfinite(out).all()


@pytest.mark.parametrize("make,d", MODELS)
def test_max_features_and_no_diff(make, d):
    X = _X(n=2, c=3, t=32)
    assert make(max_features=60).transform(X).shape == (2, 60)  # k = 10 per half and channel
    assert make(include_diff=False, max_features=60).transform(X).shape == (2, 60)


def test_channel_selection():
    assert list(select_channels(64)) == list(range(64))
    assert len(select_channels(65)) == 64
    assert len(select_channels(1000)) == 250
    np.testing.assert_array_equal(select_channels(1000, seed=3), select_channels(1000, seed=3))
    assert not np.array_equal(select_channels(1000, seed=3), select_channels(1000, seed=4))
    assert len(select_channels(10**6, max_features=16384)) == 8192  # width stays within budget


# ----- the basis comes from weights only and is not pickled -----


@pytest.mark.parametrize("make,d", MODELS)
def test_basis_is_lazy_and_not_pickled(make, d):
    t = make()
    assert t._basis is None
    t.transform(_X(n=2, c=70, t=32))  # k < d, so the basis is built
    assert t._basis is not None and t._basis.shape == (d, d)
    np.testing.assert_allclose(t._basis.T @ t._basis, np.eye(d), atol=1e-4)  # orthonormal
    assert pickle.loads(pickle.dumps(t))._basis is None


# ----- group attention over a single series equals x + o(v(norm(x))) -----


def test_chronos_single_series_block_matches_pipeline():
    torch = pytest.importorskip("torch")
    t = Chronos2Embedding(layer=8)
    pipe = t._get_pipeline()
    enc = pipe.model.encoder
    X = _X(n=4, c=1, t=64)  # 64 = 4 patches of 16: nothing is padded
    seen = {}

    def save(module, args, out):  # returns None, so the block output is left alone
        seen.setdefault("h", out.hidden_states.detach())

    hook = enc.block[7].register_forward_hook(save)
    with torch.inference_mode():
        pipe.embed([torch.from_numpy(x).float() for x in X[:, 0]])
        hook.remove()
        h = enc.final_layer_norm(seen["h"])[:, :-2]  # drop [REG] and the future patch
        expected = h.mean(1).numpy()
    np.testing.assert_allclose(t._embed_mean(X)[:, 0], expected, rtol=1e-3, atol=1e-3)


# ----- plumbing: the classifier tells the transformer about its mask channels -----


@pytest.mark.parametrize("name", ["chronos2", "mantis"])
def test_fit_transform_inline_keeps_mask_series_univariate(tmp_path, name):
    from tscglue.models import _fit_transform_inline, get_feature_transformer

    X = _X(n=3, c=2, t=32)  # one data channel + its mask channel
    np.save(tmp_path / "X.npy", X)
    _fit_transform_inline(
        name,
        0,
        1,
        str(tmp_path / "X.npy"),
        str(tmp_path),
        str(tmp_path),
        "f",
        np.float32,
        "cpu",
        False,
        1,
    )
    old = get_feature_transformer(name, seed=0).set_params(multivariate="concat").transform(X)
    np.testing.assert_array_equal(read_array("Xt_f", str(tmp_path)), old)
