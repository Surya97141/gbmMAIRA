"""Strict validation of user-supplied GitHub repository URLs and refs.

The user's URL is only *parsed* for owner/name; it is never fetched. All
network requests go to fixed GitHub hosts built from the validated parts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from .config import InvalidRequest

_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,100}$")

# First path segments on github.com that are site pages, not users/orgs.
_RESERVED_OWNERS = {
    "about", "apps", "codespaces", "collections", "contact", "customer-stories",
    "enterprise", "events", "explore", "features", "issues", "join", "login",
    "logout", "marketplace", "new", "notifications", "orgs", "organizations",
    "pricing", "pulls", "search", "settings", "site", "sponsors", "topics",
    "trending", "users",
}


@dataclass(frozen=True)
class RepoRef:
    owner: str
    name: str

    @property
    def canonical_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}"


def parse_repo_url(raw: object) -> RepoRef:
    """Accept only ``https://github.com/<owner>/<repo>[/|.git]``."""
    if not isinstance(raw, str):
        raise InvalidRequest("Repository URL must be a string.")
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw):
        raise InvalidRequest("Repository URL contains control characters.")
    s = raw.strip()
    if not s:
        raise InvalidRequest("Repository URL is required.")
    if len(s) > 200:
        raise InvalidRequest("Repository URL is too long.")
    if any(ord(c) < 0x21 or ord(c) > 0x7E for c in s):
        raise InvalidRequest("Repository URL contains whitespace or non-ASCII characters.")
    if any(c in s for c in "\\%@?#;"):
        raise InvalidRequest(
            "Repository URL must not contain credentials, query strings, fragments, "
            "or encoded characters."
        )
    parts = urlsplit(s)
    if parts.scheme != "https":
        raise InvalidRequest("Only https://github.com/<owner>/<repo> URLs are accepted.")
    # netloc must be exactly github.com: rejects userinfo, ports, subdomains,
    # IP literals, and look-alike hosts.
    if parts.netloc.lower() != "github.com" or parts.port is not None:
        raise InvalidRequest("Only repositories hosted on github.com are accepted.")
    path = parts.path
    if path.endswith("/"):
        path = path[:-1]
    if path.endswith(".git"):
        path = path[: -len(".git")]
    segs = path.split("/")
    if len(segs) != 3 or segs[0] != "":
        raise InvalidRequest(
            "Use the repository root URL, e.g. https://github.com/<owner>/<repo>. "
            "Specify a branch or tag in the separate ref field."
        )
    owner, name = segs[1], segs[2]
    if not _OWNER_RE.match(owner) or owner.lower() in _RESERVED_OWNERS:
        raise InvalidRequest("Invalid GitHub owner name.")
    if not _REPO_RE.match(name) or name in {".", ".."} or name.endswith(".git"):
        raise InvalidRequest("Invalid GitHub repository name.")
    return RepoRef(owner=owner, name=name)


def validate_ref(raw: object) -> str | None:
    """Validate an optional branch, tag, or full commit SHA.

    Conservative subset of git-check-ref-format; anything else is rejected.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise InvalidRequest("Ref must be a string.")
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw):
        raise InvalidRequest("Ref contains control characters.")
    ref = raw.strip()
    if not ref:
        return None
    if _SHA_RE.match(ref):
        return ref
    if not _REF_RE.match(ref):
        raise InvalidRequest(
            "Ref may contain only letters, digits, '.', '_', '-', '/' (max 100 chars)."
        )
    bad = (
        ref.startswith(("-", "/", "."))
        or ref.endswith(("/", ".", ".lock"))
        or ".." in ref
        or "//" in ref
        or "/." in ref
        or ref == "@"
        or ref.upper() == "HEAD"
    )
    if bad:
        raise InvalidRequest("Ref is not a safe branch, tag, or commit name.")
    return ref
