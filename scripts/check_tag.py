"""Release check: the pushed tag is signed and names the version in the package.

Run by the Package workflow. Needs the `gh` command and GITHUB_REPOSITORY, GITHUB_REF_NAME.
"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

INIT = Path(__file__).parent.parent / "find_nuclei_io" / "__init__.py"


def package_version(source: str) -> str:
    """Read `__version__` without importing the package.

    Args:
        source (str): The text of the package's `__init__.py`.

    Returns:
        str: The version.

    Raises:
        ValueError: When the text sets no `__version__`.
    """
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "__version__":
            return ast.literal_eval(node.value)
    raise ValueError("The package sets no __version__.")


def problem(tag: str, version: str, api: Callable[[str], Any]) -> str | None:
    """Say why a tag may not be released.

    Args:
        tag (str): The tag's name, such as "v0.1.0".
        version (str): The package's version.
        api (Callable[[str], Any]): Reads a path of the repository's GitHub API.

    Returns:
        str | None: What is wrong, or None when the tag is good.
    """
    if tag != f"v{version}":
        return f"The tag is {tag}, but the package's version is {version}."
    ref = api(f"git/ref/tags/{tag}")["object"]
    # Reason: a plain tag points straight at a commit and cannot carry a signature of its own.
    if ref["type"] != "tag":
        return f"{tag} is a plain tag. Make a signed one: git tag -s {tag}"
    if not api(f"git/tags/{ref['sha']}")["verification"]["verified"]:
        return f"GitHub could not verify the signature of {tag}."
    return None


def main() -> None:
    """Check the tag that started the workflow; exit with the problem when there is one."""
    repo = os.environ["GITHUB_REPOSITORY"]

    def api(path: str) -> Any:
        return json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/{path}"]))

    sys.exit(problem(os.environ["GITHUB_REF_NAME"], package_version(INIT.read_text()), api))


if __name__ == "__main__":
    main()
