import os
from dataclasses import replace

import pytest

from maira_hosted.config import (
    Deadline,
    LimitExceeded,
    Limits,
    RepoNotAccessible,
    ScanTimeout,
    UpstreamError,
)
from maira_hosted.fetcher import _assert_allowed, fetch_snapshot, safe_member_path
from maira_hosted.url_validation import RepoRef

from .conftest import SHA, FakeGitHub, make_tar

REPO = RepoRef("owner", "repo")


def _fetch(gh, tmp_path, limits=None, deadline=None, ref=None):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    snap = fetch_snapshot(REPO, ref, http=gh, limits=limits or Limits(),
                          deadline=deadline or Deadline(60), work_dir=str(work))
    return snap, work


def test_fetch_success_and_cleanup(tmp_path, supervised_tar):
    gh = FakeGitHub(tar_path=supervised_tar)
    snap, work = _fetch(gh, tmp_path)
    assert snap.commit_sha == SHA
    assert "reports/runs.csv" in snap.files
    assert snap.contents["reports/runs.csv"].startswith(b"run_id")
    assert os.listdir(work) == []  # temp dir removed
    # Only fixed GitHub hosts, with the resolved SHA in the archive URL.
    assert gh.calls[-1] == f"https://codeload.github.com/owner/repo/tar.gz/{SHA}"


def test_model_files_never_retained(tmp_path, supervised_tar):
    snap, _ = _fetch(FakeGitHub(tar_path=supervised_tar), tmp_path)
    assert "reports/artifacts/mlp.pt" in snap.files
    assert "reports/artifacts/mlp.pt" not in snap.contents


@pytest.mark.parametrize("meta", [
    {"private": True, "visibility": "private", "default_branch": "main"},
    {"private": False, "visibility": "internal", "default_branch": "main"},
    {"visibility": "public", "default_branch": "main"},  # private flag missing
])
def test_rejects_non_public(tmp_path, supervised_tar, meta):
    with pytest.raises(RepoNotAccessible):
        _fetch(FakeGitHub(tar_path=supervised_tar, meta=meta), tmp_path)


def test_not_found_repo(tmp_path):
    with pytest.raises(RepoNotAccessible):
        _fetch(FakeGitHub(meta_status=404), tmp_path)


def test_rate_limited_api(tmp_path):
    with pytest.raises(UpstreamError):
        _fetch(FakeGitHub(meta_status=403), tmp_path)


def test_ref_not_found(tmp_path, supervised_tar):
    with pytest.raises(RepoNotAccessible):
        _fetch(FakeGitHub(tar_path=supervised_tar, commit_status=404), tmp_path, ref="nope")


def test_invalid_sha_from_api(tmp_path, supervised_tar):
    with pytest.raises(UpstreamError):
        _fetch(FakeGitHub(tar_path=supervised_tar, sha="../../etc"), tmp_path)


def test_repo_size_precheck(tmp_path, supervised_tar):
    gh = FakeGitHub(tar_path=supervised_tar,
                    meta={"private": False, "size": 10**9, "default_branch": "main"})
    with pytest.raises(LimitExceeded):
        _fetch(gh, tmp_path)
    assert not any("codeload" in c for c in gh.calls)


def test_symlinks_hardlinks_special_files_and_traversal_skipped(tmp_path):
    tar = make_tar(tmp_path / "evil.tar.gz", [
        {"name": "ok.py", "data": "x = 1\n"},
        {"name": "link_to_passwd", "type": "sym", "linkname": "/etc/passwd"},
        {"name": "link_up", "type": "sym", "linkname": "../../outside"},
        {"name": "hard", "type": "lnk", "linkname": "owner-repo-0123abc/ok.py"},
        {"name": "dev", "type": "chr"},
        {"name": "fifo", "type": "fifo"},
        {"raw_name": "../../escape.py", "data": "boom"},
        {"raw_name": "/abs/path.py", "data": "boom"},
        {"raw_name": "owner-repo-0123abc/a/../../../x.py", "data": "boom"},
        {"raw_name": "owner-repo-0123abc/.git/config", "data": "[core]"},
    ])
    snap, work = _fetch(FakeGitHub(tar_path=tar), tmp_path)
    assert set(snap.files) == {"ok.py"}
    reasons = [r for _, r in snap.skipped]
    assert reasons.count("symlink_not_followed") == 2
    assert "hardlink_not_followed" in reasons
    assert reasons.count("special_file") == 2
    assert reasons.count("unsafe_path") == 4
    assert os.listdir(work) == []
    assert not (tmp_path / "escape.py").exists()


def test_submodules_listed_not_followed(tmp_path):
    tar = make_tar(tmp_path / "sm.tar.gz", [
        {"name": ".gitmodules", "data": '[submodule "lib"]\n\tpath = vendor/lib\n\turl = https://x\n'},
        {"name": "vendor/lib", "type": "dir"},
    ])
    snap, _ = _fetch(FakeGitHub(tar_path=tar), tmp_path)
    assert snap.submodules == ["vendor/lib"]
    assert not any(p.startswith("vendor/lib/") for p in snap.files)


def test_lfs_pointer_detected_not_parsed(tmp_path):
    ptr = "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 999999\n"
    tar = make_tar(tmp_path / "lfs.tar.gz", [
        {"name": "data/train.csv", "data": ptr},
        {"name": "models/m.pt", "data": ptr},
    ])
    snap, _ = _fetch(FakeGitHub(tar_path=tar), tmp_path)
    assert sorted(snap.lfs_pointers) == ["data/train.csv", "models/m.pt"]
    assert snap.contents == {}


def test_file_count_limit(tmp_path):
    tar = make_tar(tmp_path / "many.tar.gz", [{"name": f"f{i}.txt", "data": "x"} for i in range(30)])
    with pytest.raises(LimitExceeded):
        _fetch(FakeGitHub(tar_path=tar), tmp_path, limits=replace(Limits(), max_files=10))
    assert os.listdir(tmp_path / "work") == []


def test_total_size_limit(tmp_path):
    tar = make_tar(tmp_path / "big.tar.gz", [{"name": f"f{i}.bin", "data": b"\0" * 5000}
                                             for i in range(5)])
    with pytest.raises(LimitExceeded):
        _fetch(FakeGitHub(tar_path=tar), tmp_path, limits=replace(Limits(), max_extracted_bytes=12_000))


def test_individual_file_size_metadata_only(tmp_path):
    tar = make_tar(tmp_path / "f.tar.gz", [{"name": "big.csv", "data": "a,b\n" + "1,2\n" * 5000}])
    snap, _ = _fetch(FakeGitHub(tar_path=tar), tmp_path, limits=replace(Limits(), max_file_bytes=1000))
    assert "big.csv" in snap.files and "big.csv" not in snap.contents
    assert ("big.csv", "file_too_large_metadata_only") in snap.skipped


def test_download_size_limit(tmp_path, supervised_tar):
    with pytest.raises(LimitExceeded):
        _fetch(FakeGitHub(tar_path=supervised_tar), tmp_path,
               limits=replace(Limits(), max_download_bytes=100))


def test_scan_timeout(tmp_path, supervised_tar):
    t = iter(range(0, 10_000, 5))
    deadline = Deadline(7, clock=lambda: next(t))
    with pytest.raises(ScanTimeout):
        _fetch(FakeGitHub(tar_path=supervised_tar), tmp_path, deadline=deadline)
    assert os.listdir(tmp_path / "work") == []


def test_cleanup_after_download_failure(tmp_path):
    gh = FakeGitHub(download_error=UpstreamError("boom"))
    with pytest.raises(UpstreamError):
        _fetch(gh, tmp_path)
    assert os.listdir(tmp_path / "work") == []


def test_corrupt_archive(tmp_path):
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"\x1f\x8b\x08not a real gzip")
    with pytest.raises(UpstreamError):
        _fetch(FakeGitHub(tar_path=bad), tmp_path)
    assert os.listdir(tmp_path / "work") == []


@pytest.mark.parametrize("url", ["https://evil.com/x", "http://api.github.com/x",
                                 "https://169.254.169.254/latest", "https://github.com/x"])
def test_http_host_allowlist(url):
    with pytest.raises(UpstreamError):
        _assert_allowed(url)


@pytest.mark.parametrize("name,expected", [
    ("top/a/b.py", "a/b.py"), ("top/", ""), ("top", ""), ("../x", None), ("/x/y", None),
    ("top/a/../../x", None), ("top/a\\b", None), ("C:/x/y", None), ("top/.git/HEAD", None),
])
def test_safe_member_path(name, expected):
    assert safe_member_path(name) == expected
