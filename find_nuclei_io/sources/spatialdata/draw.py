"""Draw the cells of a shapes element into a mask on the image's level-0 pixel grid."""

from __future__ import annotations

import numpy as np
import shapely
from shapely import affinity
from skimage.draw import polygon as fill_polygon

from ...errors import TableProblemError
from ...model import MaskSource

CIRCLE_SEGMENTS = 16


def level0_size(image) -> tuple[int, int]:
    """(height, width) of an image element's full resolution.

    Args:
        image: A spatialdata image element (DataArray, or DataTree for a pyramid).

    Returns:
        tuple[int, int]: Pixels in y and x.
    """
    if hasattr(image, "children") and image.children:
        first = next(iter(image.children.values()))
        image = next(iter(first.dataset.data_vars.values()))
    return int(image.sizes["y"]), int(image.sizes["x"])


def to_image_pixels(sdata, element: str, image: str) -> np.ndarray:
    """The 3x3 affine matrix (x, y) from a shapes element's coordinates to the image's pixels.

    Args:
        sdata (SpatialData): The store.
        element (str): The shapes element.
        image (str): The image element.

    Returns:
        np.ndarray: The matrix.

    Raises:
        TableProblemError: The two share no coordinate system.
    """
    from spatialdata.transformations import get_transformation

    axes = {"input_axes": ("x", "y"), "output_axes": ("x", "y")}
    shapes = get_transformation(sdata.shapes[element], get_all=True)
    pixels = get_transformation(sdata.images[image], get_all=True)
    # Reason: Visium HD puts both in two coordinate systems, and spatialdata refuses to pick one of two equal paths.
    shared = [name for name in shapes if name in pixels]
    if not shared:
        raise TableProblemError(
            f'"{element}" and the image "{image}" share no coordinate system, so the cells have no place.'
        )
    to_shared = shapes[shared[0]].to_affine_matrix(**axes)
    return np.linalg.inv(pixels[shared[0]].to_affine_matrix(**axes)) @ to_shared


def same_place(sdata, mask: str, image: str) -> bool:
    """True when a mask and an image are placed by equal transformations in a coordinate system they share.

    Args:
        sdata (SpatialData): The store.
        mask (str): The mask.
        image (str): The image.

    Returns:
        bool: Whether the mask lies on the image pixel for pixel.
    """
    from spatialdata.transformations import get_transformation

    axes = {"input_axes": ("x", "y"), "output_axes": ("x", "y")}
    one = get_transformation(sdata.labels[mask], get_all=True)
    two = get_transformation(sdata.images[image], get_all=True)
    return any(
        np.allclose(one[c].to_affine_matrix(**axes), two[c].to_affine_matrix(**axes)) for c in one if c in two
    )


def cell_geometries(gdf, matrix: np.ndarray) -> np.ndarray:
    """The cells as polygons in image pixels: circles (points with a radius) become discs.

    Args:
        gdf (GeoDataFrame): The shapes element.
        matrix (np.ndarray): Its affine matrix to image pixels.

    Returns:
        np.ndarray: shapely geometries, in the element's row order.
    """
    geoms = gdf.geometry.values
    if "radius" in gdf.columns and (gdf.geom_type == "Point").all():
        geoms = shapely.buffer(geoms, gdf["radius"].to_numpy(), quad_segs=CIRCLE_SEGMENTS // 4)
    a, b, xoff = matrix[0]
    d, e, yoff = matrix[1]
    return np.array([affinity.affine_transform(g, [a, b, d, e, xoff, yoff]) for g in geoms], dtype=object)


def shapes_mask(name: str, geoms: np.ndarray, values: np.ndarray, height: int, width: int) -> MaskSource:
    """A mask that draws `geoms` with `values`, tile by tile.

    Cells are drawn in row order, so where two overlap the later one wins.

    Args:
        name (str): The mask's name.
        geoms (np.ndarray): Polygons in image pixels.
        values (np.ndarray): uint32 mask value per geometry (never 0).
        height (int): Image height in pixels.
        width (int): Image width in pixels.

    Returns:
        MaskSource: The mask.

    Raises:
        TableProblemError: A value is 0, which would draw a cell as background.
    """
    if len(values) and int(values.min()) == 0:
        raise TableProblemError("A cell would be drawn with value 0, the background.")
    tree = shapely.STRtree(geoms)

    def render(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        tile = np.zeros((y1 - y0, x1 - x0), dtype=np.uint32)
        for i in np.sort(tree.query(shapely.box(x0, y0, x1, y1))):
            for part in getattr(geoms[i], "geoms", [geoms[i]]):
                xs, ys = np.asarray(part.exterior.coords).T
                # Reason: pixel (r, c) covers [r, r+1) x [c, c+1); skimage tests the pixel's
                # integer coordinate, so shift by half a pixel to test its centre.
                rr, cc = fill_polygon(ys - y0 - 0.5, xs - x0 - 0.5, shape=tile.shape)
                tile[rr, cc] = values[i]
        return tile

    return MaskSource(name=name, height=height, width=width, render=render)
