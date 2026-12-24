"""Where a page of docs/ is for someone who has no checkout.

The wheel and the source package hold no docs/, so a message that names a
page gives its address too. The website's address is not fixed before its
first deploy: the address is the file in the repository at the tag of this
version, as the README's links are.
"""

from msoaxon import _version

# pyproject.toml's project.urls.Repository
REPOSITORY = "https://github.com/JJBalisan/msoaxon"


def url(page: str) -> str:
    """Returns the web address of docs/<page> at this version's tag.

    Args:
        page: The file's name in docs/, such as "models.md".

    Returns:
        The address; a development version gives its release's tag.
    """
    release = _version.__version__.partition(".dev")[0]
    return f"{REPOSITORY}/blob/v{release}/docs/{page}"


def named(page: str) -> str:
    """Returns the file name of docs/<page> with its web address.

    Args:
        page: The file's name in docs/, such as "models.md".

    Returns:
        The text for a message: "docs/models.md, online at https://...".
    """
    return f"docs/{page}, online at {url(page)}"
