import pytest

from maira_hosted.config import InvalidRequest
from maira_hosted.url_validation import parse_repo_url, validate_ref


@pytest.mark.parametrize("url,owner,name", [
    ("https://github.com/octo/repo", "octo", "repo"),
    ("https://github.com/octo/repo/", "octo", "repo"),
    ("https://github.com/octo/repo.git", "octo", "repo"),
    ("  https://GitHub.com/Octo-Cat/my.repo_1  ", "Octo-Cat", "my.repo_1"),
])
def test_accepts_canonical_urls(url, owner, name):
    r = parse_repo_url(url)
    assert (r.owner, r.name) == (owner, name)
    assert r.canonical_url == f"https://github.com/{owner}/{name}"


@pytest.mark.parametrize("url", [
    "http://github.com/octo/repo",                 # not https
    "https://gitlab.com/octo/repo",                # other host
    "https://github.com.evil.com/octo/repo",       # look-alike host
    "https://www.github.com/octo/repo",            # non-canonical host
    "https://api.github.com/repos/octo/repo",
    "https://user:pass@github.com/octo/repo",      # credentials
    "https://token@github.com/octo/repo",
    "https://github.com:443/octo/repo",            # port
    "https://github.com:8080/octo/repo",
    "https://127.0.0.1/octo/repo",                 # IP / local
    "https://localhost/octo/repo",
    "file:///etc/passwd",
    "git@github.com:octo/repo.git",
    "ssh://git@github.com/octo/repo",
    "https://github.com/octo",                     # no repo
    "https://github.com/octo/repo/tree/main",      # non-root path
    "https://github.com/octo/repo?x=1",
    "https://github.com/octo/repo#readme",
    "https://github.com/octo/re%2Fpo",             # encoded
    "https://github.com/octo/../repo",
    "https://github.com/octo/..",
    "https://github.com/-octo/repo",               # invalid owner
    "https://github.com/settings/repo",            # reserved
    "https://github.com/octo/re po",
    "https://github.com/octo/repö",
    "https://github.com\\octo\\repo",
    "",
    "x" * 300,
    None,
    123,
])
def test_rejects_unsafe_urls(url):
    with pytest.raises(InvalidRequest):
        parse_repo_url(url)


@pytest.mark.parametrize("ref", ["main", "v1.2.3", "feature/x-y_z", "release-2024.01",
                                 "0123456789abcdef0123456789abcdef01234567"])
def test_accepts_safe_refs(ref):
    assert validate_ref(ref) == ref


@pytest.mark.parametrize("ref", [None, "", "   "])
def test_empty_ref_is_default(ref):
    assert validate_ref(ref) is None


@pytest.mark.parametrize("ref", ["-delete", "../etc", "a/../b", "a//b", "/abs", "a/", "x.lock",
                                 ".hidden", "a/.b", "a b", "a;rm", "a@{1}", "a~1", "a^", "a:b",
                                 "HEAD", "x" * 101, "ref\n", "a\\b", 5])
def test_rejects_unsafe_refs(ref):
    with pytest.raises(InvalidRequest):
        validate_ref(ref)
