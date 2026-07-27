"""Model architectures usable by the TIMPANI trainers.

Graphormer-RT lives here (``graphormer_rt`` = molecular Graphormer architecture,
``graphormer_features`` = its SMILES featurizer, ``chrom_encoder`` = chromatography-metadata
pathway). Import the submodules directly, e.g.::

    from timp.models.graphormer_rt import GraphormerRT
    from timp.models.chrom_encoder import ChromEncoder

This ``__init__`` intentionally performs **no eager imports**: ``graphormer_rt`` needs RDKit and
``chrom_encoder`` needs pandas, and forcing those onto every ``import timp`` would break the
mock-based trainer tests. Submodule imports stay lazy.
"""
