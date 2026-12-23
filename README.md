# find-nuclei-io

Bring cell results from other tools into [Find Nuclei](https://find-nuclei.github.io/), the free viewer for
microscopy images in the browser.

It reads what another tool wrote and adds a Find Nuclei analytics run inside or next to it. The other tool's
files are not changed.

```bash
pip install find-nuclei-io
find-nuclei-io spatialdata sample.zarr
```

Then drop `sample.zarr` on the viewer: cells colour by cell type, cluster or one gene.

## SpatialData

For SpatialData stores, such as those `spatialdata-io` makes. Tested with 10x Xenium, 10x Visium HD, MERSCOPE and CosMx.
A store of several images, such as the fields of view of a CosMx, gets one mask of cells for each.

```bash
find-nuclei-io spatialdata sample.zarr            # writes sample.zarr/find_nuclei/
find-nuclei-io spatialdata sample.zarr --replace  # after the table changed
find-nuclei-io spatialdata sample.zarr --label nucleus_labels
find-nuclei-io spatialdata sample.zarr --feature Protein --unit a.u.
```

What it writes in `sample.zarr/find_nuclei/`:

- one row per cell of the mask, with the table's columns (cell type, cluster, counts), the UMAP and
  where the cell lies;
- every gene's values per cell: raw counts from `layers["counts"]` or `raw`, else `X`;
- the single transcripts, when the store has them, in tiles the viewer reads as you move around: genes only,
  without controls, and with a quality of 20 or more where the store gives one;
- the manifests that point the viewer at the mask.
- a mask of the cells, when the store keeps them only as outlines or circles (as the scverse Xenium example
  does): the cells are drawn on the image's pixel grid, so the viewer can fill, outline and colour them.

Give the UMAP of the instrument's own analysis with `--umap`, when the table has none. It takes a CSV with each
cell's name and its two coordinates, as 10x writes `analysis/umap/gene_expression_2_components/projection.csv`:

```bash
find-nuclei-io spatialdata sample.zarr --umap projection.csv
```

The viewer calls what it colours by a gene, or a protein when the table's feature types say so. For anything
else, name it with `--feature`, and give the values a unit with `--unit`; the colour bar shows it.

Which table row is which cell comes only from what the store says: the table annotates the mask or the cell
shapes, or has a column named after the mask. If the store says neither, the command stops and tells you how to set it.
Cell ids may be text or very large numbers: the cells are then numbered from 1, and your ids stay in a column of their own.

The format is described in the [analytics format guide](https://find-nuclei.github.io/docs/guides/analytics-format.html).

## Development

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
.venv/bin/python -m pytest
```

## Release

The version is in `find_nuclei_io/__init__.py`. A signed tag with that version is tested and published to PyPI by the
Package workflow; anything else is refused.

```bash
git tag -s v0.2.0 -m "find-nuclei-io 0.2.0"
git push origin v0.2.0
```

## Licence

MIT. See [LICENSE](LICENSE).
