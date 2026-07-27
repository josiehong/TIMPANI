"""Regression guard for the chromatography-condition extractor.

The bug this catches: the extractor once looked up underscore field names (column_temperature,
flow_rate, ...) while RepoRT metadata uses dot names (column.temperature, column.flowrate, ...), so
every lookup missed and EVERY dataset collapsed to the same all-default condition vector — silently
disabling the metadata conditioning for the Graphormer-RT baseline and TIMPANI-GRT.

These tests use synthetic RepoRT-schema rows (no data files) and assert that real fields actually
propagate and that different conditions produce different vectors.
"""
import numpy as np
import pandas as pd

from timp.models.chrom_encoder import (
    extract_chrom_features,
    _parse_column,
    _channel_additive_multihot,
    _gradient_points,
    TOTAL_FLOAT_DIM,
    TOTAL_INT_DIM,
)


def _row(**over):
    """A minimal RepoRT dot-schema metadata row, overridable per field."""
    base = {
        "column.name": "Waters ACQUITY UPLC BEH C18", "column.usp.code": "L1",
        "column.length": 100.0, "column.id": 2.1, "column.particle.size": 1.7,
        "column.temperature": 40.0, "column.flowrate": 0.4, "column.t0": 0.5,
        "eluent.A.h2o": 100.0, "eluent.A.formic": 0.1, "eluent.A.pH": 3.0,
        "eluent.B.acn": 100.0, "eluent.B.formic": 0.1, "eluent.B.pH": 3.0,
        "gradient.start.B": 5.0, "gradient.end.B": 95.0,
    }
    base.update(over)
    return pd.Series(base)


def test_column_fields_propagate_not_defaults():
    """Real column values must be read from dot-named fields, not fall back to defaults."""
    f, _ = _parse_column(_row(**{"column.temperature": 55.0, "column.flowrate": 0.25,
                                 "column.length": 150.0, "column.particle.size": 2.6}))
    length, col_id, particle, dead_vol, temp_k, flow = f
    assert length == 150.0
    assert abs(particle - 2.6) < 1e-4
    assert abs(flow - 0.25) < 1e-4
    assert abs(temp_k - (55.0 + 273.15)) < 1e-2   # 55 C -> K, NOT the 40 C default (313.15)


def test_different_conditions_give_different_vectors():
    """Two datasets differing only in condition must not collapse to the same vector (the bug)."""
    fa, ia = extract_chrom_features(_row(**{"column.temperature": 25.0, "column.usp.code": "L114"}))
    fb, ib = extract_chrom_features(_row(**{"column.temperature": 60.0, "column.usp.code": "L1"}))
    assert fa.shape == (TOTAL_FLOAT_DIM,) and ia.shape == (TOTAL_INT_DIM,)
    assert not np.allclose(fa, fb)   # temperature differs
    assert not np.array_equal(ia, ib)  # USP one-hot differs


def test_eluent_additive_multihot_reads_composition():
    """Additive/solvent multi-hot comes from eluent.<ch>.<component> fields."""
    row = _row(**{"eluent.A.h2o": 100.0, "eluent.A.formic": 0.1, "eluent.A.nh4form": 20.0,
                  "eluent.A.acn": 0.0})
    vec = _channel_additive_multihot(row, "A")
    assert vec.sum() >= 2          # water + formic_acid + ammonium_formate all set
    # an empty channel falls back to the 'other' slot, not all-zeros
    empty = _channel_additive_multihot(pd.Series({}), "A")
    assert empty.sum() == 1.0


def test_gradient_profile_interpolation():
    """With a real profile, the 3 sampled %B points track the program; end point hits the last %B."""
    prof = np.array([[0.0, 5.0], [10.0, 95.0], [12.0, 95.0]], dtype=np.float32)
    pts = _gradient_points(prof, pd.Series({}))
    start_b, (t1, b1, t2, b2, t3, b3) = pts[0], pts[1:]
    assert start_b == 5.0
    assert t3 == 12.0 and abs(b3 - 95.0) < 1e-3     # last point = end of run
    assert 5.0 <= b1 <= 95.0                          # monotone ramp region
