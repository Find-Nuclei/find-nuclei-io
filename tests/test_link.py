"""The join rule: a row meets a mask value only through what the store states."""

import pytest
import spatialdata

from find_nuclei_io.errors import NoStatedLinkError
from find_nuclei_io.sources.spatialdata.link import TableLink, stated_link


def read(written_stores, link):
    return spatialdata.read_zarr(written_stores[link])


def test_instance_key_on_the_mask(written_stores):
    assert stated_link(read(written_stores, "instance")) == TableLink(
        "table", "blobs_labels", "cell_id", "region"
    )


def test_obs_column_named_after_the_mask(written_stores):
    link = stated_link(read(written_stores, "column"))
    assert (link.table, link.label, link.value_column) == ("table", "blobs_labels", "blobs_labels")


def test_no_stated_link(written_stores):
    with pytest.raises(NoStatedLinkError, match="does not say which cell"):
        stated_link(read(written_stores, "none"))


def test_several_tables_picks_the_linked_one(written_stores):
    assert stated_link(read(written_stores, "two_tables")).table == "table"


def test_named_mask_that_is_not_there(written_stores):
    with pytest.raises(NoStatedLinkError, match='"nuclei"'):
        stated_link(read(written_stores, "instance"), "nuclei")
