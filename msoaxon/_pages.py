"""Where a page of docs/ is for someone who has no checkout.

The wheel and the source package hold no docs/, so a message that names a
page gives its address too. The website's address is not fixed before its
first deploy: the address is the file in the repository, at the tag of a
released version, as the README's links are, and on main for a development
version, which has no tag.
"""

from msoaxon import _version

# pyproject.toml's project.urls.Repository
REPOSITORY = "https://github.com/JJBalisan/msoaxon"


def released(version: str | None = None) -> str | None:
    """Returns the release a version is, or None for a development one.

    Args:
        version: The version; None is this source's.

    Returns:
        The version without a local part ("2.0.0rc1+local" is "2.0.0rc1"),
        or None if it has a ".dev" part: such a version is on the way to a
        release that has no tag yet.
    """
    public = (_version.__version__ if version is None else version).partition(
        "+"
    )[0]
    return None if ".dev" in public else public


def url(page: str, version: str | None = None) -> str:
    """Returns the web address of docs/<page> for a version.

    Args:
        page: The file's name in docs/, such as "models.md".
        version: The version; None is this source's.

    Returns:
        The file at the version's tag, or on main for a development
        version.
    """
    release = released(version)
    ref = "main" if release is None else f"v{release}"
    return f"{REPOSITORY}/blob/{ref}/docs/{page}"


def named(page: str, version: str | None = None) -> str:
    """Returns the file name of docs/<page> with its web address.

    Args:
        page: The file's name in docs/, such as "models.md".
        version: The version; None is this source's.

    Returns:
        The text for a message: "docs/models.md, online at https://...",
        or for a development version "docs/models.md, development
        documentation on main at https://...".
    """
    where = (
        "development documentation on main at"
        if released(version) is None
        else "online at"
    )
    return f"docs/{page}, {where} {url(page, version)}"
