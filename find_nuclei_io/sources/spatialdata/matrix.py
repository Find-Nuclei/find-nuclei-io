"""Gene values of an AnnData table: which matrix, which names, gene-major batches."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import sparse

from ...model import Expression, GeneInfo, ValuesKind

DEFAULT_FEATURE_TYPE = "Gene Expression"


def pick_matrix(adata) -> tuple[str, object, pd.DataFrame]:
    """The matrix to read, raw counts first: layers/counts, then raw/X, then X.

    Args:
        adata (AnnData): The table.

    Returns:
        tuple[str, object, pd.DataFrame]: Its source name, the matrix and the var
        table that names its columns.
    """
    if adata.layers is not None and "counts" in adata.layers:
        return "layers/counts", adata.layers["counts"], adata.var
    if adata.raw is not None:
        return "raw/X", adata.raw.X, adata.raw.var
    return "X", adata.X, adata.var


def values_kind(source: str, matrix) -> ValuesKind:
    """ "counts" for a counts layer, or a matrix that holds only whole numbers.

    Reason: raw/X is not taken at its word. scanpy's `adata.raw` often keeps
    normalised values, set before the variable genes are picked.

    Args:
        source (str): The matrix's source name from `pick_matrix`.
        matrix: The matrix.

    Returns:
        ValuesKind: "counts" or "X as stored".
    """
    if source == "layers/counts":
        return "counts"
    data = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if np.issubdtype(data.dtype, np.integer):
        return "counts"
    return "counts" if data.size and bool(np.all(np.mod(data, 1) == 0)) else "X as stored"


def gene_columns(names: list[str], ids: list[str]) -> list[str]:
    """Unique display names: the name; a repeated name becomes "name (id)"; no name, the id.

    Args:
        names (list[str]): Gene names, in matrix order.
        ids (list[str]): Gene ids, same order.

    Returns:
        list[str]: One unique name per gene.
    """
    seen: set[str] = set()
    out: list[str] = []
    for name, gid in zip(names, ids):
        col = name if name else gid
        if col in seen:
            col = f"{name} ({gid})" if name else gid
        n = 2
        base = col
        while col in seen:
            col = f"{base} {n}"
            n += 1
        seen.add(col)
        out.append(col)
    return out


def gene_infos(var: pd.DataFrame) -> list[GeneInfo]:
    """The genes of a var table: names from its index, ids from `gene_ids` when present.

    Args:
        var (pd.DataFrame): The var table of the picked matrix.

    Returns:
        list[GeneInfo]: One per matrix column.
    """
    names = [str(n) for n in var.index]
    ids = [str(i) for i in var["gene_ids"]] if "gene_ids" in var else list(names)
    kinds = (
        [str(k) for k in var["feature_types"]]
        if "feature_types" in var
        else [DEFAULT_FEATURE_TYPE] * len(names)
    )
    cols = gene_columns(names, ids)
    return [GeneInfo(c, i, n, k) for c, i, n, k in zip(cols, ids, names, kinds)]


def gene_major(matrix, object_ids: np.ndarray) -> tuple[Callable[[], Iterator[pa.RecordBatch]], int]:
    """Non-zero values as one (gene, object_id, value) batch per gene, sorted by gene then object_id.

    Args:
        matrix: Cells by genes, rows in the order of `object_ids`.
        object_ids (np.ndarray): int64 mask value of each row.

    Returns:
        tuple[Callable[[], Iterator[pa.RecordBatch]], int]: A function that yields the
        batches (genes without values are skipped), and how many values they hold.
    """
    order = np.argsort(object_ids, kind="stable")
    # Reason: reorder rows while still row-major (cheap), then convert once to
    # column-major so each gene's values are one contiguous slice.
    csc = sparse.csr_matrix(matrix)[order].tocsc()
    csc.eliminate_zeros()
    csc.sort_indices()
    ids = object_ids[order].astype(np.int64)

    def batches() -> Iterator[pa.RecordBatch]:
        for gene in range(csc.shape[1]):
            lo, hi = csc.indptr[gene], csc.indptr[gene + 1]
            if hi == lo:
                continue
            yield pa.RecordBatch.from_arrays(
                [
                    pa.array(np.full(hi - lo, gene, dtype=np.int32), type=pa.int32()),
                    pa.array(ids[csc.indices[lo:hi]], type=pa.int64()),
                    pa.array(csc.data[lo:hi].astype(np.float32), type=pa.float32()),
                ],
                names=["gene", "object_id", "value"],
            )

    return batches, int(csc.nnz)


def feature_name(genes: list[GeneInfo]) -> str:
    """What the panel's features are, from their types: "Protein" for an antibody panel, else "Gene".

    Args:
        genes (list[GeneInfo]): The panel.

    Returns:
        str: The singular name the viewer shows.
    """
    # Reason: the viewer names an unprepared store by the same rule (featureFromTypes in gene-source.ts).
    kinds = Counter(g.feature_type.lower() for g in genes)
    if not kinds or DEFAULT_FEATURE_TYPE.lower() in kinds:
        return "Gene"
    main = kinds.most_common(1)[0][0]
    return "Protein" if "protein" in main or "antibody" in main else "Gene"


def expression_of(adata, rows: np.ndarray, object_ids: np.ndarray) -> Expression:
    """The table's gene values for the kept rows.

    Args:
        adata (AnnData): The table.
        rows (np.ndarray): Positions of the kept rows.
        object_ids (np.ndarray): Their mask values.

    Returns:
        Expression: Genes, values kind and per-gene batches.
    """
    source, matrix, var = pick_matrix(adata)
    kept = matrix[rows] if sparse.issparse(matrix) else np.asarray(matrix)[rows]
    batches, nonzero = gene_major(kept, object_ids)
    genes = gene_infos(var)
    return Expression(genes, values_kind(source, kept), source, batches, nonzero, feature=feature_name(genes))
