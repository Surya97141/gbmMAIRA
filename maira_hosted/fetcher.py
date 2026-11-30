"""Fetch a public GitHub repository snapshot safely.

* Only api.github.com and codeload.github.com are contacted.
* Visibility is verified via the GitHub API (``private`` must be false).
* The ref is resolved to an immutable commit SHA before download.
* The tarball is streamed to a disposable temp dir with a byte cap.
* Archive members are read in memory; nothing from the archive is written to
  disk, so path traversal cannot touch the filesystem. A minimal bounded tar
  reader (not ``tarfile``) rejects oversized pax/long-name headers. Symlinks, hardlinks,
  device files, unsafe paths, submodules, and Git LFS pointers are skipped and
  reported, never followed.
"""

from __future__ import annotations

import gzip
import os
import posixpath
import re
import tempfile
import zlib
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import quote, urlsplit

from .config import (
    ArchiveRejected,
    Deadline,
    LimitExceeded,
    Limits,
    RepoNotAccessible,
    UpstreamError,
)
from .url_validation import RepoRef

ALLOWED_HOSTS = {"api.github.com", "codeload.github.com"}
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"

# Extensions whose contents we retain (bounded) for static parsing.
RETAINED_EXTENSIONS = {
    ".py", ".ipynb", ".r", ".csv", ".tsv", ".json", ".npz", ".md", ".rst",
    ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".lock",
}
RETAINED_NAMES = {
    "dockerfile", "pipfile", "license", "licence", "copying", "makefile",
    ".gitmodules", ".python-version", "readme",
}


class HttpClient(Protocol):
    def get_json(self, url: str, headers: dict[str, str], timeout: float) -> tuple[int, Any]: ...

    def download(
        self,
        url: str,
        headers: dict[str, str],
        dest_path: str,
        max_bytes: int,
        deadline: Deadline,
        timeout: float,
    ) -> int: ...


def _assert_allowed(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS:
        raise UpstreamError("Refusing to contact a non-GitHub host.")


class HttpxClient:
    """Production HTTP client. Redirects are disabled; hosts are allowlisted."""

    def __init__(self) -> None:
        import httpx

        self._httpx = httpx
        # trust_env=False: ignore .netrc / proxy env so no ambient credentials leak.
        self._client = httpx.Client(follow_redirects=False, trust_env=False)

    def get_json(self, url: str, headers: dict[str, str], timeout: float) -> tuple[int, Any]:
        _assert_allowed(url)
        try:
            resp = self._client.get(url, headers=headers, timeout=timeout)
        except self._httpx.HTTPError as exc:
            raise UpstreamError("Could not reach GitHub.") from exc
        if len(resp.content) > 2 * 1024 * 1024:
            raise UpstreamError("Unexpectedly large GitHub API response.")
        try:
            body = resp.json()
        except ValueError:
            body = None
        return resp.status_code, body

    def download(
        self,
        url: str,
        headers: dict[str, str],
        dest_path: str,
        max_bytes: int,
        deadline: Deadline,
        timeout: float,
    ) -> int:
        _assert_allowed(url)
        total = 0
        try:
            with self._client.stream("GET", url, headers=headers, timeout=timeout) as resp:
                if resp.status_code != 200:
                    raise UpstreamError(f"GitHub archive download failed (HTTP {resp.status_code}).")
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise LimitExceeded("Repository archive exceeds the download size limit.")
                with open(dest_path, "wb") as fh:
                    for chunk in resp.iter_bytes(64 * 1024):
                        total += len(chunk)
                        if total > max_bytes:
                            raise LimitExceeded(
                                "Repository archive exceeds the download size limit."
                            )
                        deadline.check("download")
                        fh.write(chunk)
        except self._httpx.HTTPError as exc:
            raise UpstreamError("Repository archive download failed.") from exc
        return total


@dataclass
class FileEntry:
    path: str
    size: int
    retained: bool = False


@dataclass
class RepoSnapshot:
    owner: str
    name: str
    ref_requested: str | None
    resolved_ref: str
    commit_sha: str
    files: dict[str, FileEntry] = field(default_factory=dict)
    contents: dict[str, bytes] = field(default_factory=dict)
    folders: set[str] = field(default_factory=set)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    lfs_pointers: list[str] = field(default_factory=list)
    submodules: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _headers() -> dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "maira-hosted-analyzer",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.environ.get("MAIRA_GITHUB_TOKEN")
    if token:
        # Optional, read-only token used only to raise GitHub API rate limits.
        h["Authorization"] = f"Bearer {token}"
    return h


def safe_member_path(name: str) -> str | None:
    """Map an archive member name to a repo-relative path, or None if unsafe.

    GitHub tarballs place everything under a single ``<owner>-<repo>-<sha>/``
    directory; that component is stripped.
    """
    if not name or "\x00" in name or "\\" in name:
        return None
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        return None
    parts = name.split("/")
    if any(p == ".." for p in parts):
        return None
    parts = [p for p in parts if p not in ("", ".")]
    if len(parts) < 2:
        return ""  # top-level directory itself
    rel = "/".join(parts[1:])
    norm = posixpath.normpath(rel)
    if norm.startswith("../") or norm == ".." or norm.startswith("/"):
        return None
    if any(p == ".git" for p in norm.split("/")):
        return None
    return norm


def _should_retain(path: str) -> bool:
    base = posixpath.basename(path).lower()
    ext = posixpath.splitext(base)[1]
    stem = posixpath.splitext(base)[0]
    return ext in RETAINED_EXTENSIONS or base in RETAINED_NAMES or stem in RETAINED_NAMES


TAR_BLOCK = 512
_REGULAR = {b"0", b"\0", b"7"}
_SPECIAL = {b"3", b"4", b"6"}
_META = {b"x", b"g", b"L", b"K"}
_MAX_CHAINED_META = 4


@dataclass
class TarEntry:
    name: str
    size: int
    kind: str  # file | dir | symlink | hardlink | special


def _tar_number(field_bytes: bytes) -> int:
    if field_bytes[:1] and field_bytes[0] & 0x80:
        raise ArchiveRejected("Repository archive uses unsupported base-256 tar fields.")
    raw = field_bytes.split(b"\0", 1)[0].strip(b" ")
    if not raw:
        return 0
    if not re.fullmatch(rb"[0-7]{1,12}", raw):
        raise ArchiveRejected("Repository archive has a malformed tar header.")
    return int(raw, 8)


def _checksum_ok(block: bytes) -> bool:
    stored = _tar_number(block[148:156])
    body = block[:148] + b" " * 8 + block[156:]
    unsigned = sum(body)
    signed = unsigned - 256 * sum(1 for b in body if b > 127)
    return stored in (unsigned, signed)


def _parse_pax(data: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    pos = 0
    while pos < len(data):
        if data[pos:].strip(b"\0") == b"":
            break
        sp = data.find(b" ", pos, pos + 12)
        if sp < 0 or not data[pos:sp].isdigit():
            raise ArchiveRejected("Repository archive has a malformed pax header.")
        length = int(data[pos:sp])
        record = data[pos:pos + length]
        if length <= sp - pos + 1 or len(record) != length or not record.endswith(b"\n"):
            raise ArchiveRejected("Repository archive has a malformed pax header.")
        key, eq, value = record[sp - pos + 1:-1].partition(b"=")
        if not eq:
            raise ArchiveRejected("Repository archive has a malformed pax header.")
        k = key.decode("ascii", "replace")
        if k.startswith("GNU.sparse"):
            raise ArchiveRejected("Repository archive uses unsupported sparse files.")
        out[k] = value.decode("utf-8", "replace")
        pos += length
    return out


class _BoundedStream:
    """Reads decompressed tar bytes with a hard cap on the total."""

    def __init__(self, fh: Any, cap: int) -> None:
        self._fh = fh
        self._cap = cap
        self.total = 0

    def read(self, n: int) -> bytes:
        data = self._fh.read(n)
        self.total += len(data)
        if self.total > self._cap:
            raise LimitExceeded("Repository archive expands beyond the size limit.")
        return data

    def read_exact(self, n: int) -> bytes:
        chunks = []
        left = n
        while left > 0:
            chunk = self.read(min(left, 1024 * 1024))
            if not chunk:
                raise ArchiveRejected("Repository archive is truncated.")
            chunks.append(chunk)
            left -= len(chunk)
        return b"".join(chunks)

    def skip(self, n: int) -> None:
        left = n
        while left > 0:
            chunk = self.read(min(left, 64 * 1024))
            if not chunk:
                raise ArchiveRejected("Repository archive is truncated.")
            left -= len(chunk)


def _padded(size: int) -> int:
    return (size + TAR_BLOCK - 1) // TAR_BLOCK * TAR_BLOCK


def iter_tar(stream: _BoundedStream, limits: Limits, deadline: Deadline):
    """Yield (TarEntry, reader) for each entry of an uncompressed tar stream.

    A minimal, bounded tar reader used instead of ``tarfile``, which buffers pax
    and GNU long-name headers of any size in memory. Only ustar/pax/GNU-longname
    headers are accepted; metadata headers larger than
    ``limits.max_tar_metadata_bytes``, base-256 fields, sparse files, unknown
    entry types, and bad checksums reject the whole archive. ``reader(n)`` returns
    up to ``n`` bytes of the current entry's data; unread data is skipped.
    """
    pending: dict[str, str] = {}
    chained = 0
    entries = 0
    while True:
        block = stream.read(TAR_BLOCK)
        if not block or block == b"\0" * TAR_BLOCK:
            return  # end-of-archive marker (or clean EOF)
        if len(block) != TAR_BLOCK:
            raise ArchiveRejected("Repository archive is truncated.")
        entries += 1
        if entries > limits.max_entries:
            raise LimitExceeded("Repository has too many archive entries.")
        deadline.check("archive extraction")
        if not _checksum_ok(block):
            raise ArchiveRejected("Repository archive has an invalid tar checksum.")
        typeflag = block[156:157]
        size = _tar_number(block[124:136])

        if typeflag in _META:
            chained += 1
            if chained > _MAX_CHAINED_META:
                raise ArchiveRejected("Repository archive has too many chained tar headers.")
            if size > limits.max_tar_metadata_bytes:
                raise ArchiveRejected("Repository archive has an oversized tar metadata header.")
            data = stream.read_exact(_padded(size))[:size]
            if typeflag == b"x":
                pending.update(_parse_pax(data))
            elif typeflag == b"L":
                pending["path"] = data.split(b"\0", 1)[0].decode("utf-8", "replace")
            elif typeflag == b"K":
                pending["linkpath"] = data.split(b"\0", 1)[0].decode("utf-8", "replace")
            # b"g" (pax global, e.g. GitHub's commit comment) is ignored.
            continue
        chained = 0

        name = block[0:100].split(b"\0", 1)[0].decode("utf-8", "replace")
        if block[257:262] == b"ustar":
            prefix = block[345:500].split(b"\0", 1)[0].decode("utf-8", "replace")
            if prefix:
                name = prefix + "/" + name
        if "path" in pending:
            name = pending["path"]
        if "size" in pending:
            if not pending["size"].isdigit() or len(pending["size"]) > 15:
                raise ArchiveRejected("Repository archive has a malformed pax size.")
            size = int(pending["size"])
        pending = {}

        if typeflag in _REGULAR:
            kind = "file"
        elif typeflag == b"5":
            kind = "dir"
        elif typeflag == b"2":
            kind = "symlink"
        elif typeflag == b"1":
            kind = "hardlink"
        elif typeflag in _SPECIAL:
            kind = "special"
        else:
            raise ArchiveRejected("Repository archive contains an unsupported entry type.")
        consumed = 0

        def reader(n: int, _size: int = size) -> bytes:
            nonlocal consumed
            n = min(n, _size - consumed)
            data = stream.read_exact(n) if n > 0 else b""
            consumed += len(data)
            return data

        yield TarEntry(name=name, size=size, kind=kind), reader
        stream.skip(_padded(size) - consumed)


def read_tarball(
    tar_path: str,
    snapshot: RepoSnapshot,
    limits: Limits,
    deadline: Deadline,
) -> RepoSnapshot:
    """Read a gzipped tarball into ``snapshot`` without writing any member to disk."""
    declared_total = 0
    retained_total = 0
    stream_cap = limits.max_extracted_bytes + limits.max_entries * 2 * TAR_BLOCK + (1 << 20)
    try:
        with open(tar_path, "rb") as raw, gzip.GzipFile(fileobj=raw, mode="rb") as gz:
            stream = _BoundedStream(gz, stream_cap)
            for member, read in iter_tar(stream, limits, deadline):
                rel = safe_member_path(member.name)
                if rel is None:
                    snapshot.skipped.append(("<unsafe path>", "unsafe_path"))
                    continue
                if rel == "":
                    continue
                if member.kind == "symlink":
                    snapshot.skipped.append((rel, "symlink_not_followed"))
                    continue
                if member.kind == "hardlink":
                    snapshot.skipped.append((rel, "hardlink_not_followed"))
                    continue
                if member.kind == "dir":
                    snapshot.folders.add(rel)
                    continue
                if member.kind != "file":
                    snapshot.skipped.append((rel, "special_file"))
                    continue
                if len(snapshot.files) >= limits.max_files:
                    raise LimitExceeded(
                        f"Repository has more than {limits.max_files} files."
                    )
                declared_total += member.size
                if declared_total > limits.max_extracted_bytes:
                    raise LimitExceeded("Repository content exceeds the total size limit.")
                entry = FileEntry(path=rel, size=member.size)
                snapshot.files[rel] = entry
                parent = posixpath.dirname(rel)
                while parent:
                    snapshot.folders.add(parent)
                    parent = posixpath.dirname(parent)

                if member.size <= 1024 or _should_retain(rel):
                    if member.size > limits.max_file_bytes:
                        snapshot.skipped.append((rel, "file_too_large_metadata_only"))
                        continue
                    if retained_total + member.size > limits.max_retained_bytes:
                        snapshot.skipped.append((rel, "retained_budget_exhausted"))
                        continue
                    data = read(member.size)
                    if data.startswith(LFS_POINTER_PREFIX):
                        snapshot.lfs_pointers.append(rel)
                        continue
                    if not _should_retain(rel):
                        continue  # small file read only for LFS-pointer detection
                    snapshot.contents[rel] = data
                    retained_total += len(data)
                    entry.retained = True
    except (OSError, EOFError, zlib.error) as exc:
        raise UpstreamError("Repository archive could not be read safely.") from exc

    gm = snapshot.contents.get(".gitmodules")
    if gm is not None:
        for m in re.finditer(rb"(?m)^\s*path\s*=\s*(\S+)\s*$", gm):
            snapshot.submodules.append(m.group(1).decode("utf-8", "replace")[:200])
    return snapshot


def fetch_snapshot(
    repo: RepoRef,
    ref: str | None,
    *,
    http: HttpClient,
    limits: Limits,
    deadline: Deadline,
    work_dir: str | None = None,
) -> RepoSnapshot:
    """Verify visibility, resolve ref → SHA, download, and read the archive.

    All temporary data lives in a TemporaryDirectory removed before returning,
    including on error.
    """
    headers = _headers()
    owner_q = quote(repo.owner, safe="")
    name_q = quote(repo.name, safe="")
    api = f"https://api.github.com/repos/{owner_q}/{name_q}"

    status, meta = http.get_json(api, headers, limits.http_timeout_seconds)
    deadline.check("repository lookup")
    if status in (401, 403, 429) and not (isinstance(meta, dict) and "private" in meta):
        raise UpstreamError("GitHub API rate limit or access error; try again later.")
    if status != 200 or not isinstance(meta, dict):
        raise RepoNotAccessible("Repository not found or not public.")
    if meta.get("private") is not False or meta.get("visibility", "public") != "public":
        raise RepoNotAccessible("Only public repositories can be analyzed.")
    size_kib = meta.get("size")
    if isinstance(size_kib, int) and size_kib > limits.max_repo_kib:
        raise LimitExceeded("Repository is larger than the allowed size.")

    resolved = ref or meta.get("default_branch")
    if not isinstance(resolved, str) or not resolved:
        raise UpstreamError("Could not determine the default branch.")
    status, commit = http.get_json(
        f"{api}/commits/{quote(resolved, safe='')}", headers, limits.http_timeout_seconds
    )
    deadline.check("ref resolution")
    if status != 200 or not isinstance(commit, dict):
        raise RepoNotAccessible("Branch, tag, or commit not found in this repository.")
    sha = commit.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise UpstreamError("GitHub returned an invalid commit id.")

    snapshot = RepoSnapshot(
        owner=repo.owner,
        name=repo.name,
        ref_requested=ref,
        resolved_ref=resolved,
        commit_sha=sha,
    )
    with tempfile.TemporaryDirectory(prefix="maira-job-", dir=work_dir) as tmp:
        tar_path = os.path.join(tmp, "repo.tar.gz")
        http.download(
            f"https://codeload.github.com/{owner_q}/{name_q}/tar.gz/{sha}",
            {"User-Agent": headers["User-Agent"]},
            tar_path,
            limits.max_download_bytes,
            deadline,
            limits.http_timeout_seconds,
        )
        read_tarball(tar_path, snapshot, limits, deadline)
    return snapshot
