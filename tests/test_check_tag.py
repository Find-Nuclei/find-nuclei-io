"""The release check: only a signed tag that names the package's version is published."""

import importlib.util
from pathlib import Path

import pytest

import find_nuclei_io

SCRIPT = Path(__file__).parent.parent / "scripts" / "check_tag.py"
spec = importlib.util.spec_from_file_location("check_tag", SCRIPT)
check_tag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_tag)


def api(kind: str = "tag", verified: bool = True):
    """GitHub's answers for one tag."""
    answers = {
        "git/ref/tags/v0.1.0": {"object": {"type": kind, "sha": "abc"}},
        "git/tags/abc": {"verification": {"verified": verified}},
    }
    return answers.__getitem__


def test_a_signed_tag_with_the_right_version_passes():
    assert check_tag.problem("v0.1.0", "0.1.0", api()) is None


def test_another_version_is_refused():
    assert "version is 0.2.0" in check_tag.problem("v0.1.0", "0.2.0", api())


def test_a_plain_or_unverified_tag_is_refused():
    assert "plain tag" in check_tag.problem("v0.1.0", "0.1.0", api(kind="commit"))
    assert "could not verify" in check_tag.problem("v0.1.0", "0.1.0", api(verified=False))


def test_reads_the_version_the_package_reports():
    source = f'"""Doc."""\n\n__version__ = "{find_nuclei_io.__version__}"\n'
    assert check_tag.package_version(source) == find_nuclei_io.__version__
    with pytest.raises(ValueError):
        check_tag.package_version("x = 1\n")
