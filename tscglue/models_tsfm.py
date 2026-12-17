import math

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from tscglue.utils import require_torch as _require_torch

MULTIVARIATE_MODES = ("budget", "concat")


def _check_multivariate(mode):
    if mode not in MULTIVARIATE_MODES:
        raise ValueError(f"multivariate must be one of {MULTIVARIATE_MODES}, got {mode!r}")


def select_channels(n_channels, max_channels=64, max_features=16384, n_parts=2, seed=0):
    """Channels the budget path embeds: all up to ``max_channels``, otherwise a seeded subset of
    max(max_channels, ceil(C / 4)). Depends only on C and the seed, never on the data. The subset
    is also kept small enough that one feature per channel and part fits ``max_features``."""
    n = n_channels if n_channels <= max_channels else max(max_channels, math.ceil(n_channels / 4))
    n = min(n, max(1, max_features // n_parts))
    if n >= n_channels:
        return np.arange(n_channels)
    return np.sort(np.random.default_rng(seed).permutation(n_channels)[:n])


def _right_basis(W):
    """Right singular vectors of W (d_out x d), best direction first, as a (d, d) float32 array."""
    torch = _require_torch()
    _, _, Vt = torch.linalg.svd(W.detach().float().cpu(), full_matrices=False)
    return Vt.T.numpy().astype(np.float32)


def _budget_transform(embed, basis, X, include_diff, max_channels, max_features, seed):
    """The multivariate budget path shared by Chronos-2 and Mantis (C > 1).

    ``embed(X)`` maps (N, C', T) to (N, C', d), one embedding per channel on its own. Each d-dim
    half (series, first difference) is projected onto the first k columns of ``basis()`` with
    k = min(d, max_features // (n_halves * C')). Nothing is fitted on X: a case's features depend
    on that case only.
    """
    X = np.asarray(X, dtype=np.float32)
    n_parts = 2 if include_diff else 1
    ch = select_channels(X.shape[1], max_channels, max_features, n_parts, seed)
    Xc = np.ascontiguousarray(X[:, ch])
    parts = [embed(Xc)]
    if include_diff:
        parts.append(embed(np.diff(Xc, axis=-1)))
    d = parts[0].shape[-1]
    k = max(1, min(d, max_features // (n_parts * len(ch))))
    if k < d:
        P = basis()[:, :k]
        parts = [p @ P for p in parts]
    return np.concatenate(parts, -1).reshape(len(X), -1)


def _use_budget(multivariate, n_channels, n_mask_channels):
    """Budget path only when the original data (without appended mask channels) has C > 1."""
    return multivariate == "budget" and n_channels - n_mask_channels > 1


class Chronos2Embedding(BaseEstimator, TransformerMixin):
    """Extracts Chronos [REG] token embeddings.

    Chronos-2 (decoder-only): [REG] at [-2]
    Chronos-Bolt (encoder-decoder): [REG] at [-1]

    Univariate data (one channel) always gets the [REG] embedding above. For C > 1 channels,
    ``multivariate`` picks the procedure:

    "budget" (default, Chronos-2 only)
        Embeds up to ``max_channels`` channels (a seeded subset of max(``max_channels``,
        ceil(C / 4)) when there are more). Each chosen channel, and its first difference, goes
        through the first ``layer`` encoder blocks on its own; the output is read after the
        final layer norm and averaged over the observed patches. Each half is then projected
        onto the top right singular vectors of block ``layer + 1``'s attention input weights
        (q, k, v, with the layer norm gains folded in) so the features have at most
        ``max_features`` columns. Nothing is fitted on data: the basis comes from the model
        weights, and every case is transformed on its own.
    "concat"
        Every channel's [REG] embedding, concatenated (``2 * 768 * C`` columns with the diff).
        Also used for Chronos-Bolt models.

    Parameters
    ----------
    layer : int, default=8
        Number of encoder blocks run in the budget path (1 to 11 of 12).
    max_features : int, default=16384
        Most columns the budget path returns.
    max_channels : int, default=64
        Channels kept as they are; above this, a subset of max(max_channels, ceil(C / 4)).
    random_state : int, default=0
        Seed of the channel subset.
    n_mask_channels : int, default=0
        The last ``n_mask_channels`` channels of X are missing-value masks appended by TSCGlue.
        Data that has one channel plus masks is univariate and keeps the "concat" path.
    """

    def __init__(
        self,
        model_id="amazon/chronos-2",
        batch_size=256,
        device="cpu",
        include_diff=True,
        verbose=False,
        multivariate="budget",
        layer=8,
        max_features=16384,
        max_channels=64,
        random_state=0,
        n_mask_channels=0,
    ):
        self.model_id = model_id
        self.batch_size = batch_size
        self.device = device
        self.include_diff = include_diff
        self.verbose = verbose
        self.multivariate = multivariate
        self.layer = layer
        self.max_features = max_features
        self.max_channels = max_channels
        self.random_state = random_state
        self.n_mask_channels = n_mask_channels
        self._pipeline = None
        self._basis = None

    @property
    def _is_bolt(self):
        return "bolt" in self.model_id

    def _get_pipeline(self):
        if self._pipeline is None:
            from chronos import BaseChronosPipeline

            if self.verbose:
                print(f"[Chronos2Embedding] loading {self.model_id} ...", flush=True)
            self._pipeline = BaseChronosPipeline.from_pretrained(
                self.model_id, device_map=self.device
            )
            if self.verbose:
                print("[Chronos2Embedding] model loaded", flush=True)
        return self._pipeline

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pipeline"] = None
        state["_basis"] = None
        return state

    def fit(self, X, y=None):
        return self

    # ----- budget path (C > 1) -----

    def _encoder(self):
        return self._get_pipeline().model.encoder

    def _chronos_basis(self):
        if self._basis is None:
            enc = self._encoder()
            self._check_layer(enc)
            attn = enc.block[self.layer].layer[0]  # 0-based: the block after the ``layer`` run
            a = attn.self_attention
            torch = _require_torch()
            W = torch.cat([a.q.weight, a.k.weight, a.v.weight])
            # The embedding is h / rms(h) * g_final; block ``layer`` reads h / rms(h) * g_attn.
            self._basis = _right_basis(W * (attn.layer_norm.weight / enc.final_layer_norm.weight))
        return self._basis

    def _check_layer(self, enc):
        if not 1 <= self.layer < len(enc.block):
            raise ValueError(f"layer must be in [1, {len(enc.block) - 1}], got {self.layer!r}")

    @staticmethod
    def _single_channel_block(blk, h, pos, ext):
        """One encoder block for series that are their own group.

        Group attention over a single series is x + o(v(norm(x))) (softmax over one key is 1), so
        the batch-wide group mask that ``pipeline.embed`` builds is not needed.
        """
        h = blk.layer[0](h, position_ids=pos, attention_mask=ext)[0]
        gsa = blk.layer[1]
        mha = gsa.self_attention
        h = h + mha.o(mha.v(gsa.layer_norm(h)))
        return blk.layer[2](h)

    def _embed_mean(self, X):
        """(N, C, T) -> (N, C, 768): every channel on its own, mean over observed patches after
        ``layer`` blocks (and the final layer norm)."""
        torch = _require_torch()
        model = self._get_pipeline().model
        enc = model.encoder
        self._check_layer(enc)
        N, C, _ = X.shape
        flat = torch.from_numpy(np.ascontiguousarray(X.reshape(N * C, -1), dtype=np.float32))
        out = []
        with torch.inference_mode():
            for s in range(0, len(flat), self.batch_size):
                ctx = flat[s : s + self.batch_size].to(model.device)
                B = ctx.shape[0]
                patched, attn_mask, (loc, scale) = model._prepare_patched_context(
                    context=ctx, context_mask=None
                )
                emb = model.input_patch_embedding(patched)
                reg_ids = torch.full((B, 1), model.config.reg_token_id, device=emb.device)
                emb = torch.cat([emb, model.shared(reg_ids)], dim=-2)
                ones = torch.ones(B, 1, dtype=model.dtype, device=emb.device)
                attn_mask = torch.cat([attn_mask.to(model.dtype), ones], dim=-1)
                fut, _ = model._prepare_patched_future(None, None, (loc, scale), 1, B)
                emb = torch.cat([emb, model.input_patch_embedding(fut)], dim=-2)
                attn_mask = torch.cat([attn_mask, ones], dim=-1)
                n_patch = patched.shape[1]
                pos = torch.arange(emb.shape[1], device=emb.device).unsqueeze(0)
                ext = enc._expand_and_invert_time_attention_mask(attn_mask, emb.dtype)
                h = emb
                for blk in enc.block[: self.layer]:
                    h = self._single_channel_block(blk, h, pos, ext)
                h = enc.final_layer_norm(h)
                w = attn_mask[:, :n_patch].unsqueeze(-1)
                out.append(((h[:, :n_patch] * w).sum(1) / w.sum(1).clamp(min=1)).float().cpu())
        return torch.cat(out).numpy().reshape(N, C, -1)

    def _budget(self, X):
        return _budget_transform(
            self._embed_mean,
            self._chronos_basis,
            X,
            self.include_diff,
            self.max_channels,
            self.max_features,
            self.random_state,
        )

    # ----- concat path (every channel's [REG] token) -----

    def _embed_channel(self, X):
        torch = _require_torch()
        pipeline = self._get_pipeline()
        n_batches = (len(X) + self.batch_size - 1) // self.batch_size
        with torch.inference_mode():
            reg_idx = -1 if self._is_bolt else -2
            all_embs = []
            for batch_idx, i in enumerate(range(0, len(X), self.batch_size)):
                batch = [torch.from_numpy(x.squeeze(0)).float() for x in X[i : i + self.batch_size]]
                embeddings, _ = pipeline.embed(batch)
                if self._is_bolt:
                    vecs = embeddings[:, reg_idx, :].detach().cpu().float().numpy()
                else:
                    vecs = np.stack(
                        [e[0, reg_idx, :].detach().cpu().float().numpy() for e in embeddings]
                    )
                all_embs.append(vecs)
                if self.verbose:
                    print(f"[Chronos2Embedding] batch {batch_idx + 1}/{n_batches}", flush=True)
        return np.vstack(all_embs)

    def _embed(self, X):
        if X.shape[1] == 1:
            return self._embed_channel(X)
        return np.hstack([self._embed_channel(X[:, i : i + 1, :]) for i in range(X.shape[1])])

    def transform(self, X):
        _check_multivariate(self.multivariate)
        if not self._is_bolt and _use_budget(self.multivariate, X.shape[1], self.n_mask_channels):
            return self._budget(X)
        emb = self._embed(X)
        if self.include_diff:
            diff_emb = self._embed(np.diff(X, axis=-1))
            return np.hstack([emb, diff_emb])
        return emb


MANTIS_OUTPUT_TOKENS = ("combined", "cls_token", "mean_token")


class MantisEmbedding(BaseEstimator, TransformerMixin):
    """Extracts MantisV2 frozen embeddings per channel. Resizes input to 512 timesteps.

    The defaults (3rd transformer layer, [CLS] token + patch-token mean) follow the MantisV2
    paper's setting for frozen features (arXiv 2602.17868).

    Parameters
    ----------
    device : str, default="cpu"
    include_diff : bool, default=True
        Also embed the first difference of each channel.
    layer : int, default=2
        Transformer layer whose output is used, 0-based (0 to 5); negative values count from
        the end (-1 is the last layer). The layers after it are removed, so they are not run.
    output_token : {"combined", "cls_token", "mean_token"}, default="combined"
        "cls_token": the [CLS] token (256 values); "mean_token": the mean of the patch tokens
        (256); "combined": both concatenated (512).
    multivariate : {"budget", "concat"}, default="budget"
        Univariate data (one channel) is embedded as described above. For C > 1 channels,
        "concat" concatenates every channel's embedding (``output_token`` as set). "budget"
        embeds up to ``max_channels`` channels (a seeded subset of max(``max_channels``,
        ceil(C / 4)) when there are more); each channel and its first difference is run on its
        own through the layers up to ``layer`` and averaged over the patch tokens ([CLS] is
        not used; ``output_token`` is ignored). Each 256-dim half is projected onto the top
        right singular vectors of the next layer's attention input weights (wQKV, with the
        norm1 gain folded in), so the features have at most ``max_features`` columns. Nothing
        is fitted on data: the basis comes from the model weights, and every case is
        transformed on its own.
    max_features : int, default=16384
        Most columns the budget path returns.
    max_channels : int, default=64
        Channels kept as they are; above this, a subset of max(max_channels, ceil(C / 4)).
    random_state : int, default=0
        Seed of the channel subset.
    n_mask_channels : int, default=0
        The last ``n_mask_channels`` channels of X are missing-value masks appended by TSCGlue.
        Data that has one channel plus masks is univariate and keeps the "concat" path.
    """

    def __init__(
        self,
        device="cpu",
        include_diff=True,
        layer=2,
        output_token="combined",
        multivariate="budget",
        max_features=16384,
        max_channels=64,
        random_state=0,
        n_mask_channels=0,
    ):
        self.device = device
        self.include_diff = include_diff
        self.layer = layer
        self.output_token = output_token
        self.multivariate = multivariate
        self.max_features = max_features
        self.max_channels = max_channels
        self.random_state = random_state
        self.n_mask_channels = n_mask_channels
        self._model = None
        self._network = None
        self._basis = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_model"] = None
        state["_network"] = None
        state["_basis"] = None
        return state

    def fit(self, X, y=None):
        return self

    def _get_model(self):
        if self._model is None:
            from mantis.architecture import MantisV2
            from mantis.trainer import MantisTrainer

            if self.output_token not in MANTIS_OUTPUT_TOKENS:
                raise ValueError(
                    f"output_token must be one of {MANTIS_OUTPUT_TOKENS}, got {self.output_token!r}"
                )
            network = MantisV2(device=self.device, output_token=self.output_token).from_pretrained(
                "paris-noah/MantisV2"
            )
            n_layers = len(network.transf_unit.transformer.layers)
            if not -n_layers <= self.layer < n_layers:
                raise ValueError(
                    f"layer must be in [{-n_layers}, {n_layers - 1}], got {self.layer!r}"
                )
            network.return_transf_layer = self.layer % n_layers
            network.remove_transf_layers()
            self._model = MantisTrainer(device=self.device, network=network)
        return self._model

    # ----- budget path (C > 1) -----

    def _get_network(self):
        """The full network (``_get_model`` drops the layers after ``layer``; the basis needs the
        next one)."""
        if self._network is None:
            from mantis.architecture import MantisV2

            network = MantisV2(device=self.device).from_pretrained("paris-noah/MantisV2")
            network.eval()
            self._network = network
        return self._network

    def _n_run(self):
        """Number of transformer layers run in the budget path."""
        n = len(self._get_network().transf_unit.transformer.layers)
        if not -n <= self.layer < n:
            raise ValueError(f"layer must be in [{-n}, {n - 1}], got {self.layer!r}")
        k = self.layer % n + 1
        if k >= n:
            raise ValueError("the budget path needs a layer after the one read; use layer < 5")
        return k

    def _mantis_basis(self):
        if self._basis is None:
            L = self._get_network().transf_unit.transformer.layers[self._n_run()]
            self._basis = _right_basis(L.attention.wQKV.weight * L.norm1.scale)
        return self._basis

    def _embed_mean(self, X, batch=512):
        """(N, C, T) -> (N, C, 256): every channel on its own, mean of the patch tokens after
        the first ``layer + 1`` transformer layers."""
        torch = _require_torch()
        import torch.nn.functional as F

        net = self._get_network()
        n_run = self._n_run()
        unit = net.transf_unit
        N, C, _ = X.shape
        flat = np.ascontiguousarray(X.reshape(N * C, -1), dtype=np.float32)
        dev = next(net.parameters()).device
        out = []
        with torch.inference_mode():
            for s in range(0, len(flat), batch):
                x = torch.tensor(flat[s : s + batch], dtype=torch.float).unsqueeze(1)
                x = F.interpolate(x, size=512, mode="linear", align_corners=False).to(dev)
                tok = net.tokgen_unit(x)
                cls = unit.cls_token.expand(tok.shape[0], 1, -1)
                h = torch.cat([tok, cls], dim=1)[:, None]
                for layer in unit.transformer.layers[:n_run]:
                    h = layer(h)
                out.append(h[:, 0, :-1].mean(1).float().cpu())  # patch tokens; [CLS] is last
        return torch.cat(out).numpy().reshape(N, C, -1)

    def _budget(self, X):
        return _budget_transform(
            self._embed_mean,
            self._mantis_basis,
            X,
            self.include_diff,
            self.max_channels,
            self.max_features,
            self.random_state,
        )

    # ----- concat path -----

    def _embed_channel(self, X):
        torch = _require_torch()
        import torch.nn.functional as F

        X_r = F.interpolate(
            torch.tensor(X, dtype=torch.float), size=512, mode="linear", align_corners=False
        ).numpy()
        return self._get_model().transform(X_r)

    def _embed(self, X):
        if X.shape[1] == 1:
            return self._embed_channel(X)
        return np.hstack([self._embed_channel(X[:, i : i + 1, :]) for i in range(X.shape[1])])

    def transform(self, X):
        _check_multivariate(self.multivariate)
        if _use_budget(self.multivariate, X.shape[1], self.n_mask_channels):
            return self._budget(X)
        emb = self._embed(X)
        if self.include_diff:
            diff_emb = self._embed(np.diff(X, axis=-1))
            return np.hstack([emb, diff_emb])
        return emb


def download_models():
    """Pre-download all HF models to local cache (run before offline/SLURM)."""
    import time

    from huggingface_hub import snapshot_download

    repos = [
        "paris-noah/MantisV2",
        "amazon/chronos-2",
        "amazon/chronos-bolt-tiny",
        "amazon/chronos-bolt-mini",
        "amazon/chronos-bolt-small",
        "amazon/chronos-bolt-base",
    ]

    for i, repo in enumerate(repos, 1):
        print(f"[{i}/{len(repos)}] Downloading {repo} ...", flush=True)
        t0 = time.time()
        snapshot_download(repo)
        print(f"[{i}/{len(repos)}] Cached {repo} in {time.time() - t0:.1f}s", flush=True)

    print("All models cached.", flush=True)
