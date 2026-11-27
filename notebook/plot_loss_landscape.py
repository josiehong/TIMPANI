#!/usr/bin/env python
"""Loss-landscape figures: downstream loss surface around the TL vs TIMPANI initialization
(GIN), following Li et al. (2018) --- two random filter-normalized directions, shared per
target so the TL and TIMPANI panels are directly comparable.

Runs on every target that still has a GIN meta-init checkpoint (report0183, 0185, 0264 span
both modes). report0183 also writes the main-text names (loss_landscape_{tl,timpani}); the
others feed the appendix grid (loss_landscape_{target}_{tl,timpani}). CPU by default so it does
not contend with GPU training; set LL_DEVICE=cuda:0 to override.

For the camera-ready, report0183 also writes a single 1x2 figure (TL | TIMPANI, shared color
scale) sized for one ACM column: loss_landscape_report0183_pair.pdf.

Reads checkpoints_timp/{timp_align_<t>_gin_fold0, tl_init_smrt}.pt + each target's NPZ.
Writes doc/latex/figure/loss_landscape_*.pdf (+ .png previews).  Runs from any directory.
"""
import warnings, os, sys
warnings.filterwarnings("ignore")
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# White (low loss / basin) -> cornflowerblue -> navy (high loss), matching the paper's Fig-3
# palette. Convention: LIGHTER = lower loss (so TIMPANI's basin reads light/white).
CMAP = LinearSegmentedColormap.from_list("white_cfb", ["white", "cornflowerblue", "#1f3d7a"])

plt.rcParams.update({   # shared figure style (matches Figs 1-4)
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ".")
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
from timp.models.gnn import GNN
from timp.models.gnn_features import EDGE_FEAT_DIM, NODE_FEAT_DIM, smiles_to_gnn_graph
from timp.data.utils import canonicalize_and_dedup, determine_thr, load_smiles_and_rt, normalize_rt, kfold_split

GNN_ARCH = dict(emb_dim=300, num_layers=5, n_mlp_layers=2, dropout=0.1, readout="mean", heads=4)
DEV = os.environ.get("LL_DEVICE", "cpu")            # CPU by default (does not fight GPU training)
GRID, SPAN = 21, 1.0
TL_CK = "checkpoints_timp/tl_init_smrt.pt"          # single-source SMRT GIN init (shared)
TARGETS = ["report0183", "report0185", "report0264", "report0027", "report0401"]  # 0401 auto-skips until checkpoint exists
OUT = "doc/latex/figure"
SP = OUT                                            # PNG previews go next to the PDFs
os.makedirs(OUT, exist_ok=True)


def _model():
    return GNN(node_in_feats=NODE_FEAT_DIM, edge_in_feats=EDGE_FEAT_DIM, backbone="gin", **GNN_ARCH).to(DEV)


def _load(ck):
    return {k: v.float().to(DEV) for k, v in torch.load(ck, map_location="cpu")["model"].items()}


def _dir(ref):  # random dir, per-tensor filter-normalized to |ref|
    d = {}
    for k, p in ref.items():
        r = torch.randn_like(p)
        d[k] = r * (p.norm() / (r.norm() + 1e-10)) if p.dim() > 0 else torch.zeros_like(p)
    return d


def _draw(a, X, Yg, Z, vmax):
    """One contour panel; the black star marks the initialization (grid center)."""
    a.contourf(X, Yg, Z, levels=np.linspace(0, vmax, 19), cmap=CMAP)
    a.contour(X, Yg, Z, levels=np.linspace(0, vmax, 10), colors="0.35", linewidths=0.25, alpha=0.4)
    a.plot(0, 0, marker="*", ms=6, color="black", markeredgecolor="white", markeredgewidth=0.5)
    cl = Z[Z.shape[0] // 2, Z.shape[1] // 2]            # center (initialization) loss
    a.text(0.04, 0.96, f"$L={cl:.2f}$", transform=a.transAxes, ha="left", va="top",
           fontsize=6.5, color="white",
           bbox=dict(boxstyle="round,pad=0.15", fc="#1f3d7a", ec="none", alpha=0.85))
    a.set_xlabel(r"$\delta_1$"); a.set_aspect("equal")


def _panel(X, Yg, Z, vmax, name):
    """TL and TIMPANI panels share vmax (per target) so their surfaces are directly comparable."""
    fig, a = plt.subplots(figsize=(1.6, 1.6))
    _draw(a, X, Yg, Z, vmax)
    a.set_ylabel(r"$\delta_2$")
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{SP}/{name}.png", dpi=140, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _pair(X, Yg, Ztl, Zmp, vmax, name):
    """1x2 figure (TL | TIMPANI) on one shared color scale, sized for a single ACM column."""
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75), sharey=True)
    for a, Z, title in ((axes[0], Ztl, "TL"), (axes[1], Zmp, "TIMPANI")):
        _draw(a, X, Yg, Z, vmax)
        a.set_title(title, pad=3)
    axes[0].set_ylabel(r"$\delta_2$")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{SP}/{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def run_target(T):
    timp_ck = f"checkpoints_timp/timp_align_{T}_gin_s42_fold0.pt"   # canonical seed-42 init (seeded name avoids churn)
    if not os.path.exists(timp_ck):
        print(f"[landscape] {T}: no GIN checkpoint ({timp_ck}); skipping", flush=True); return None
    torch.manual_seed(0)
    smiles, rt = load_smiles_and_rt(f"data/processed_graph/dataset_graph_{T}.npz")
    rt = np.asarray(rt, np.float32); thr = determine_thr(rt)
    if thr > 0:
        keep = rt > thr; smiles = [s for s, k in zip(smiles, keep) if k]; rt = rt[keep]
    cs, crt, _ = canonicalize_and_dedup(smiles, rt)
    graphs = [smiles_to_gnn_graph(s) for s in cs]
    tr, _ = kfold_split(cs, 0, n_splits=5, seed=42)
    rm, rs = normalize_rt(crt[tr])
    G = [g for g in graphs if g is not None]
    Y = torch.tensor([(crt[i] - rm) / (rs + 1e-8) for i in range(len(cs)) if graphs[i] is not None],
                     dtype=torch.float32).to(DEV)
    timp0, tl0 = _load(timp_ck), _load(TL_CK)
    d1, d2 = _dir(timp0), _dir(timp0)                 # shared directions (normed to TIMPANI init)
    m = _model(); m.eval()
    axis = np.linspace(-SPAN, SPAN, GRID)

    def surface(center):
        Z = np.zeros((GRID, GRID))
        for i, a in enumerate(axis):
            for j, b in enumerate(axis):
                m.load_state_dict({k: center[k] + a * d1[k] + b * d2[k] for k in center})
                with torch.no_grad():
                    Z[j, i] = torch.nn.functional.huber_loss(m.predict(G, None, DEV), Y, delta=1.0).item()
        return Z

    print(f"[landscape] {T}: TL surface ...", flush=True);      Ztl = surface(tl0)
    print(f"[landscape] {T}: TIMPANI surface ...", flush=True);  Zmp = surface(timp0)
    c = GRID // 2
    print(f"[landscape] {T}: center loss TL={Ztl[c,c]:.2f} TIMPANI={Zmp[c,c]:.2f}", flush=True)
    X, Yg = np.meshgrid(axis, axis); vmax = max(Ztl.max(), Zmp.max())
    _panel(X, Yg, Ztl, vmax, f"loss_landscape_{T}_tl")
    _panel(X, Yg, Zmp, vmax, f"loss_landscape_{T}_timpani")
    if T == "report0183":                             # main-text figure keeps its original names
        _panel(X, Yg, Ztl, vmax, "loss_landscape_tl")
        _panel(X, Yg, Zmp, vmax, "loss_landscape_timpani")
        _pair(X, Yg, Ztl, Zmp, vmax, "loss_landscape_report0183_pair")   # camera-ready 1x2 figure
    return (T, Ztl[c, c], Zmp[c, c])


if __name__ == "__main__":
    print(f"[landscape] device={DEV}", flush=True)
    res = [r for r in (run_target(T) for T in TARGETS) if r]
    print("[landscape] center losses (TL -> TIMPANI):")
    for T, a, b in res:
        print(f"  {T}: {a:.2f} -> {b:.2f}")
