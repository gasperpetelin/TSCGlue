import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from tscglue.utils import require_torch as _require_torch


class Chronos2Embedding(BaseEstimator, TransformerMixin):
    """Extracts Chronos [REG] token embeddings.

    Chronos-2 (decoder-only): [REG] at [-2]
    Chronos-Bolt (encoder-decoder): [REG] at [-1]
    """

    def __init__(
        self,
        model_id="amazon/chronos-2",
        batch_size=256,
        device="cpu",
        include_diff=True,
        verbose=False,
    ):
        self.model_id = model_id
        self.batch_size = batch_size
        self.device = device
        self.include_diff = include_diff
        self.verbose = verbose
        self._pipeline = None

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
        return state

    def fit(self, X, y=None):
        return self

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
    """

    def __init__(self, device="cpu", include_diff=True, layer=2, output_token="combined"):
        self.device = device
        self.include_diff = include_diff
        self.layer = layer
        self.output_token = output_token
        self._model = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_model"] = None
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
