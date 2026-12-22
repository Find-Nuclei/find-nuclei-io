"""Which matrix, which values, which names."""

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from find_nuclei_io.model import GeneInfo
from find_nuclei_io.sources.spatialdata.matrix import (
    feature_name,
    gene_columns,
    gene_major,
    pick_matrix,
    values_kind,
)


def test_gene_names_unique():
    assert gene_columns(["A", "A", ""], ["x1", "x2", "x3"]) == ["A", "A (x2)", "x3"]


def test_gene_names_unique_even_when_id_repeats_too():
    assert gene_columns(["A", "A", "A"], ["x", "x", "x"]) == ["A", "A (x)", "A (x) 2"]


def test_raw_counts_first():
    a = AnnData(X=np.ones((2, 2), dtype=np.float32))
    a.layers["counts"] = np.ones((2, 2))
    assert pick_matrix(a)[0] == "layers/counts"
    b = AnnData(X=np.ones((2, 2), dtype=np.float32))
    b.raw = b.copy()
    assert pick_matrix(b)[0] == "raw/X"


def test_whole_number_x_is_counts_and_normalised_x_is_not():
    assert values_kind("X", sparse.csr_matrix(np.array([[0, 2.0], [3.0, 0]]))) == "counts"
    assert values_kind("X", np.array([[0.5, 1.2]])) == "X as stored"
    assert values_kind("layers/counts", np.array([[0.5]])) == "counts"


def test_raw_x_is_counts_only_when_whole():
    assert values_kind("raw/X", np.array([[0.0, 3.0]])) == "counts"
    assert values_kind("raw/X", sparse.csr_matrix(np.array([[0, 0.69]]))) == "X as stored"


def test_gene_major_sorted_and_without_zeros():
    m = sparse.csr_matrix(np.array([[0, 2, 1], [5, 0, 3]], dtype=np.float32))
    batches, nonzero = gene_major(m, np.array([9, 4]))
    rows = [r for b in batches() for r in zip(*(c.to_pylist() for c in b.columns))]
    assert nonzero == 4
    assert rows == [(0, 4, 5.0), (1, 9, 2.0), (2, 4, 3.0), (2, 9, 1.0)]


def test_one_batch_per_gene_and_readable_twice():
    m = sparse.csr_matrix(np.array([[1, 0, 2], [3, 0, 4]], dtype=np.float32))
    batches, _ = gene_major(m, np.array([1, 2]))
    first = [b.column(0).to_pylist() for b in batches()]
    assert first == [[0, 0], [2, 2]]
    assert [b.column(0).to_pylist() for b in batches()] == first


def panel(*types):
    return [GeneInfo(f"F{i}", f"ID{i}", f"F{i}", t) for i, t in enumerate(types)]


def test_a_protein_panel_is_named_protein():
    assert feature_name(panel("Antibody Capture", "Antibody Capture", "Blank Codeword")) == "Protein"
    assert feature_name(panel("Protein Expression")) == "Protein"


def test_genes_win_in_a_mixed_panel_and_by_default():
    assert feature_name(panel("Protein Expression", "Protein Expression", "Gene Expression")) == "Gene"
    assert feature_name(panel("Something Else")) == "Gene"
    assert feature_name([]) == "Gene"
