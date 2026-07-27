"""
Chromatographic Parameter Vector (CPV) encoder for Li et al. 2025 (MDL-TL).

CPV = concat([z_Grad, z_Comp, z_CT, z_CCP])

Four sub-encoders:
  AE-1 (gradient):  autoencoder on gradient program segments
  AE-2 (eluent):    autoencoder on mobile phase composition
  Word2Vec (column type): 10-dim embedding for USP column code string
  Numerical (6-dim): [length, ID, particle_size, temperature, flow_rate, dead_time]

Metadata source: data/RepoRT/processed_data/{ID}_*/{ID}_metadata.tsv

Reference: Li Y et al., Anal. Chem. 2025, 97(31), 16788-16795.
           https://github.com/DLUT-datas/MDL-TL
"""
import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


# ── Raw metadata extraction ─────────────────────────────────────────────────────

def find_metadata_tsv(data_root, report_id):
    """Find the metadata TSV for a given RepoRT subset ID."""
    # ID is an integer like 184 → look for 0184_* directory
    id_str = str(report_id).zfill(4)
    # Try both naming conventions: "0027_MethodName/" (CLAUDE.md) and "0027/" (actual server layout)
    for dir_pattern in (f"{id_str}_*", id_str):
        pattern = os.path.join(data_root, "RepoRT", "processed_data",
                               dir_pattern, f"{id_str}_metadata.tsv")
        matches = glob.glob(pattern)
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Metadata TSV not found for report{id_str} in "
        f"{os.path.join(data_root, 'RepoRT', 'processed_data')}"
    )


def load_metadata(data_root, report_id):
    """
    Load metadata TSV for a RepoRT subset.
    Returns a dict of chromatographic parameters.
    """
    tsv_path = find_metadata_tsv(data_root, report_id)
    df = pd.read_csv(tsv_path, sep="\t")
    # Return as dict (first row = dataset-level parameters)
    # Note: metadata may have one row (dataset-level) or per-compound rows
    # Use dataset-level info (first row or summary)
    if len(df) == 0:
        return {}
    row = df.iloc[0]
    return row.to_dict()


def extract_gradient_features(meta):
    """
    Extract gradient program features from metadata dict.

    Format: start %B, up to 3 inflection points (time, %B), padded with 0.
    Includes one-hot for additives and pH.

    Returns np.ndarray shape (gradient_feat_dim,)
    """
    features = []

    # Gradient start: A channel → B channel percentages
    for ch in ("A", "B", "C", "D"):
        for endpoint in ("start", "end"):
            key = f"gradient.{endpoint}.{ch}"
            val = meta.get(key, 0.0)
            features.append(float(val) if pd.notna(val) else 0.0)

    # pH of eluents A and B
    for ch in ("A", "B"):
        key = f"eluent.{ch}.pH"
        val = meta.get(key, 7.0)
        features.append(float(val) if pd.notna(val) else 7.0)

    return np.array(features, dtype=np.float32)


def extract_eluent_features(meta):
    """
    Extract mobile phase (eluent) composition features.

    Returns np.ndarray with organic solvent fractions + additive indicators.
    """
    features = []
    solvents = ["h2o", "meoh", "acn", "iproh", "acetone", "hex", "chcl3", "ch2cl2", "hept"]
    additives = ["formic", "acetic", "trifluoroacetic", "phosphor",
                 "nh4ac", "nh4form", "nh4carb", "nh4bicarb",
                 "nh4f", "nh4oh", "trieth", "triprop", "tribut",
                 "nndimethylhex", "medronic"]

    for ch in ("A", "B"):
        for s in solvents:
            key = f"eluent.{ch}.{s}"
            val = meta.get(key, 0.0)
            features.append(float(val) if pd.notna(val) else 0.0)
        for a in additives:
            key = f"eluent.{ch}.{a}"
            val = meta.get(key, 0.0)
            # Binary indicator: is additive present?
            features.append(1.0 if (pd.notna(val) and float(val) > 0.0) else 0.0)

    return np.array(features, dtype=np.float32)


def extract_numerical_features(meta):
    """
    6-dim numerical column parameters: [length, ID, particle_size, temperature, flow_rate, t0]
    """
    keys = [
        "column.length",
        "column.id",
        "column.particle.size",
        "column.temperature",
        "column.flowrate",
        "column.t0",
    ]
    vals = []
    for k in keys:
        v = meta.get(k, 0.0)
        vals.append(float(v) if pd.notna(v) else 0.0)
    return np.array(vals, dtype=np.float32)


def extract_usp_code(meta):
    """Return USP code string, e.g. 'L1', 'L68'."""
    code = meta.get("column.usp.code", "")
    return str(code) if pd.notna(code) else ""


# ── Word2Vec column type encoder ───────────────────────────────────────────────

class Word2VecColumnEncoder:
    """
    Simple Word2Vec-like column type encoder.
    Maps USP code strings to 10-dim vectors.
    Trained via gensim Word2Vec on corpus of USP codes from RepoRT.
    """

    def __init__(self, emb_dim=10):
        self.emb_dim = emb_dim
        self.model = None
        self.vocab = {}

    def fit(self, usp_codes):
        """Train Word2Vec on list of USP code strings."""
        try:
            from gensim.models import Word2Vec
            # Treat each code as a single-word sentence
            sentences = [[code] for code in usp_codes if code]
            if not sentences:
                self._fit_fallback(usp_codes)
                return
            self.model = Word2Vec(sentences, vector_size=self.emb_dim,
                                   window=1, min_count=1, workers=1, seed=42)
        except ImportError:
            # Fallback: random fixed embeddings per unique code
            self._fit_fallback(usp_codes)

    def _fit_fallback(self, usp_codes):
        """Fallback: assign deterministic random embedding per code."""
        unique = sorted(set(c for c in usp_codes if c))
        rng = np.random.RandomState(42)
        for code in unique:
            self.vocab[code] = rng.randn(self.emb_dim).astype(np.float32)

    def transform(self, usp_code):
        """Return 10-dim embedding for a USP code string."""
        if self.model is not None:
            try:
                return self.model.wv[usp_code].astype(np.float32)
            except KeyError:
                return np.zeros(self.emb_dim, dtype=np.float32)
        return self.vocab.get(usp_code, np.zeros(self.emb_dim, dtype=np.float32))

    def save(self, path):
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"vocab": self.vocab, "emb_dim": self.emb_dim,
                          "has_gensim_model": self.model is not None}, f)
        if self.model is not None:
            self.model.save(path + ".w2v")

    def load(self, path):
        import pickle
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.vocab = state["vocab"]
        self.emb_dim = state["emb_dim"]
        if state.get("has_gensim_model", False):
            try:
                from gensim.models import Word2Vec
                self.model = Word2Vec.load(path + ".w2v")
            except Exception:
                self.model = None


# ── AE encoders for gradient and eluent ────────────────────────────────────────

class SimpleAE(nn.Module):
    """Simple autoencoder for fixed-size feature vectors."""

    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return z, x_hat

    def encode(self, x):
        return self.encoder(x)


def train_ae(ae, X, n_epochs=100, lr=1e-3, batch_size=256, device="cpu"):
    """Train a simple AE on data matrix X."""
    from torch.utils.data import TensorDataset, DataLoader
    ae = ae.to(device)
    X_t = torch.from_numpy(X).float().to(device)
    ds = TensorDataset(X_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(ae.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(n_epochs):
        ae.train()
        for (xb,) in loader:
            optimizer.zero_grad()
            _, x_hat = ae(xb)
            loss = criterion(x_hat, xb)
            loss.backward()
            optimizer.step()
    return ae


# ── Full CPV encoder ────────────────────────────────────────────────────────────

class CPVEncoder:
    """
    Full CPV encoder combining AE-1, AE-2, Word2Vec, and numerical features.

    Encoding for a single dataset (one set of chromatographic conditions):
      z_Grad : AE-1 encoder output
      z_Comp : AE-2 encoder output
      z_CT   : Word2Vec column type embedding (10-dim)
      z_CCP  : 6-dim numerical vector

    CPV = concat([z_Grad, z_Comp, z_CT, z_CCP])
    """

    def __init__(self, ae1_hidden=16, ae2_hidden=16, word2vec_dim=10):
        self.ae1_hidden = ae1_hidden
        self.ae2_hidden = ae2_hidden
        self.word2vec_dim = word2vec_dim
        self.ae1 = None
        self.ae2 = None
        self.w2v = Word2VecColumnEncoder(emb_dim=word2vec_dim)
        self.grad_scaler = StandardScaler()
        self.eluent_scaler = StandardScaler()
        self.num_scaler = StandardScaler()
        self._is_fitted = False

    @property
    def cpv_dim(self):
        return self.ae1_hidden + self.ae2_hidden + self.word2vec_dim + 6

    def fit(self, metadata_list, device="cpu", n_epochs=100):
        """
        Fit all encoders on a list of metadata dicts (from all source datasets).

        Parameters
        ----------
        metadata_list : list[dict] — one dict per dataset (from load_metadata)
        """
        grad_feats = np.stack([extract_gradient_features(m) for m in metadata_list])
        eluent_feats = np.stack([extract_eluent_features(m) for m in metadata_list])
        num_feats = np.stack([extract_numerical_features(m) for m in metadata_list])
        usp_codes = [extract_usp_code(m) for m in metadata_list]

        # Fit scalers
        self.grad_scaler.fit(grad_feats)
        self.eluent_scaler.fit(eluent_feats)
        self.num_scaler.fit(num_feats)

        # Train AE-1 (gradient)
        X_grad = self.grad_scaler.transform(grad_feats).astype(np.float32)
        self.ae1 = SimpleAE(X_grad.shape[1], self.ae1_hidden)
        self.ae1 = train_ae(self.ae1, X_grad, n_epochs=n_epochs, device=device)

        # Train AE-2 (eluent)
        X_eluent = self.eluent_scaler.transform(eluent_feats).astype(np.float32)
        self.ae2 = SimpleAE(X_eluent.shape[1], self.ae2_hidden)
        self.ae2 = train_ae(self.ae2, X_eluent, n_epochs=n_epochs, device=device)

        # Train Word2Vec
        self.w2v.fit(usp_codes)

        self._is_fitted = True

    def encode(self, meta, device="cpu"):
        """
        Encode one metadata dict → CPV vector (float32 numpy array).
        """
        assert self._is_fitted, "Call fit() before encode()"

        grad_feat = extract_gradient_features(meta).reshape(1, -1)
        elu_feat = extract_eluent_features(meta).reshape(1, -1)
        num_feat = extract_numerical_features(meta).reshape(1, -1)
        usp_code = extract_usp_code(meta)

        X_grad = self.grad_scaler.transform(grad_feat).astype(np.float32)
        X_elu = self.eluent_scaler.transform(elu_feat).astype(np.float32)
        X_num = self.num_scaler.transform(num_feat).astype(np.float32)

        self.ae1.to(device).eval()
        self.ae2.to(device).eval()
        with torch.no_grad():
            z_grad = self.ae1.encode(torch.from_numpy(X_grad).to(device)).cpu().numpy()
            z_elu = self.ae2.encode(torch.from_numpy(X_elu).to(device)).cpu().numpy()

        z_ct = self.w2v.transform(usp_code).reshape(1, -1)
        z_ccp = X_num

        cpv = np.concatenate([z_grad, z_elu, z_ct, z_ccp], axis=1).squeeze(0)
        return cpv.astype(np.float32)

    def save(self, path):
        import pickle
        state = {
            "ae1_hidden": self.ae1_hidden,
            "ae2_hidden": self.ae2_hidden,
            "word2vec_dim": self.word2vec_dim,
            "grad_scaler": self.grad_scaler,
            "eluent_scaler": self.eluent_scaler,
            "num_scaler": self.num_scaler,
        }
        if self.ae1 is not None:
            state["ae1_state"] = self.ae1.state_dict()
            state["ae1_in_dim"] = next(self.ae1.parameters()).shape[1]
        if self.ae2 is not None:
            state["ae2_state"] = self.ae2.state_dict()
            state["ae2_in_dim"] = next(self.ae2.parameters()).shape[1]
        with open(path, "wb") as f:
            pickle.dump(state, f)
        self.w2v.save(path + ".w2v")

    def load(self, path):
        import pickle
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.ae1_hidden = state["ae1_hidden"]
        self.ae2_hidden = state["ae2_hidden"]
        self.word2vec_dim = state["word2vec_dim"]
        self.grad_scaler = state["grad_scaler"]
        self.eluent_scaler = state["eluent_scaler"]
        self.num_scaler = state["num_scaler"]
        if "ae1_state" in state:
            self.ae1 = SimpleAE(state["ae1_in_dim"], self.ae1_hidden)
            self.ae1.load_state_dict(state["ae1_state"])
        if "ae2_state" in state:
            self.ae2 = SimpleAE(state["ae2_in_dim"], self.ae2_hidden)
            self.ae2.load_state_dict(state["ae2_state"])
        self.w2v.load(path + ".w2v")
        self._is_fitted = True
