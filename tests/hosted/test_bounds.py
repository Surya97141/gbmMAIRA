"""Finding 2 (memory bounds before parsing) and finding 5 (malformed JSON):
oversized or hostile inputs produce bounded errors, never crashes."""

from __future__ import annotations

import gzip
import io
import json
import tracemalloc
import zipfile

import numpy as np
import pytest

from maira_hosted import extract as extract_mod
from maira_hosted.config import ArchiveRejected, Deadline, LimitExceeded, Limits
from maira_hosted.extract import analyze_python, extract_evidence, parse_json_result, parse_npz
from maira_hosted.fetcher import RepoSnapshot, read_tarball

from .conftest import PREFIX, SHA, make_tar

L = Limits()


def _peak(fn):
    tracemalloc.start()
    try:
        out = fn()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# ── Python ─────────────────────────────────────────────────────────────

def test_large_python_not_ast_parsed():
    src = "import torch\nfrom sklearn.metrics import f1_score\n" + "x = [1, 2, 3]\n" * 150_000
    assert len(src) > 2_000_000
    facts, peak = _peak(lambda: analyze_python("big.py", src, L.max_python_parse_bytes))
    assert facts.parsed is False
    assert {"torch", "sklearn.metrics"} <= facts.imports
    assert peak < 40 * 1024 * 1024  # ast.parse would need ~500 MB


def test_small_python_still_parsed():
    facts = analyze_python("s.py", "import numpy\nnp.random.seed(0)\n", L.max_python_parse_bytes)
    assert facts.parsed and facts.seed_lines == [2]


# ── NPZ ────────────────────────────────────────────────────────────────

def _npz_with_header(name: str, shape: tuple[int, ...], payload: bytes = b"") -> bytes:
    header = {"descr": "<f8", "fortran_order": False, "shape": shape}
    h = repr(header).encode()
    h += b" " * ((64 - (10 + len(h) + 1) % 64) % 64) + b"\n"
    npy = b"\x93NUMPY\x01\x00" + len(h).to_bytes(2, "little") + h + payload
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name + ".npy", npy)
    return buf.getvalue()


@pytest.mark.parametrize("shape", [(10**12,), (50_000_000,), (2**62, 2**62)])
def test_npz_lying_shape_never_allocated(shape):
    data = _npz_with_header("val_accuracy", shape, b"\0" * 4096)
    assert len(data) < 10_000
    rf, peak = _peak(lambda: parse_npz("r.npz", data, L))
    assert rf.observations == []
    assert any("declared size" in n for n in rf.notes)
    assert peak < 5 * 1024 * 1024


def test_npz_valid_metrics_still_read():
    buf = io.BytesIO()
    np.savez(buf, val_accuracy=np.array([0.5, 0.7, 0.6]))
    rf = parse_npz("r.npz", buf.getvalue(), L)
    assert {o.kind: o.value for o in rf.observations} == {"max": 0.7, "min": 0.5, "last": 0.6}


# ── JSON ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("doc", [
    b'{"accuracy": 1' + b"0" * 400 + b"}",                       # float overflow
    json.dumps({"accuracy": [0.5] * 1001 + ["oops"]}).encode(),   # string after 1000 items
    json.dumps({"loss": [0.5, None, 0.4]}).encode(),               # null in list
    json.dumps({"accuracy": [True, 1e308, -1e308]}).encode(),
    b'{"accuracy": ' + b"9" * 5000 + b"}",                        # int digit limit
    b"[" * 100_000,                                               # recursion
])
def test_malformed_json_is_bounded(doc):
    rf = parse_json_result("results/metrics.json", doc, L, [])
    assert rf.error is None or isinstance(rf.error, str)


def test_mixed_list_keeps_numeric_values():
    rf = parse_json_result("r.json", json.dumps({"loss": [0.9] * 1001 + [0.1, "x"]}).encode(),
                           L, [])
    best = {o.kind: o.value for o in rf.observations}
    assert best["best"] == 0.1


def test_json_size_cap():
    big = json.dumps({"accuracy": [0.5] * 400_000}).encode()
    rf = parse_json_result("r.json", big, Limits(max_json_bytes=1024), [])
    assert rf.error and "not parsed" in rf.error


def test_one_bad_file_does_not_fail_scan(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise ValueError("bad csv")

    monkeypatch.setattr(extract_mod, "parse_csv", boom)
    snap = RepoSnapshot("o", "r", None, "main", SHA)
    for path, data in {"a.csv": b"x,accuracy\n1,0.5\n", "b.py": b"import sklearn\n"}.items():
        from maira_hosted.fetcher import FileEntry

        snap.files[path] = FileEntry(path, len(data), True)
        snap.contents[path] = data
    ev = extract_evidence(snap, L, Deadline(10))
    assert [r.error for r in ev.result_files] == ["could not be parsed (ValueError)"]
    assert ev.code and "sklearn" in ev.code[0].imports


# ── Archives ───────────────────────────────────────────────────────────

def _hdr(name: str, size: int, typeflag: bytes = b"0", size_field: bytes | None = None,
         bad_checksum: bool = False) -> bytes:
    h = bytearray(512)
    h[0:len(name)] = name.encode()
    h[100:108] = b"0000644\0"
    h[108:116] = b"0000000\0"
    h[116:124] = b"0000000\0"
    h[124:136] = size_field if size_field is not None else f"{size:011o}\0".encode()
    h[136:148] = b"00000000000\0"
    h[156:157] = typeflag
    h[257:263] = b"ustar\0"
    h[263:265] = b"00"
    h[148:156] = b" " * 8
    chk = sum(h) + (1 if bad_checksum else 0)
    h[148:156] = f"{chk:06o}\0 ".encode()
    return bytes(h)


def _pad(data: bytes) -> bytes:
    return data + b"\0" * ((512 - len(data) % 512) % 512)


def _archive(tmp_path, *parts: bytes):
    raw = b"".join(parts) + b"\0" * 1024
    p = tmp_path / "a.tar.gz"
    p.write_bytes(gzip.compress(raw))
    return p


def _read(path, limits=L):
    snap = RepoSnapshot("o", "r", None, "main", SHA)
    return read_tarball(str(path), snap, limits, Deadline(30))


def test_handcrafted_archive_reads(tmp_path):
    body = b"a,accuracy\n1,0.5\n"
    p = _archive(tmp_path, _hdr(PREFIX, 0, b"5"), _hdr(PREFIX + "r.csv", len(body)), _pad(body))
    snap = _read(p)
    assert snap.contents == {"r.csv": body}


def test_oversized_pax_header_rejected_without_buffering(tmp_path):
    size = 8 * 1024 * 1024
    pax = _pad(b"\0" * size)
    p = _archive(tmp_path, _hdr("pax", size, b"x"), pax, _hdr(PREFIX + "a.txt", 0))
    peak = 0
    tracemalloc.start()
    try:
        with pytest.raises(ArchiveRejected, match="oversized"):
            _read(p)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 * 1024 * 1024  # tarfile buffered the whole header (320 MB for 80 MB)


@pytest.mark.parametrize("flag", [b"L", b"K", b"g"])
def test_oversized_gnu_and_global_headers_rejected(tmp_path, flag):
    size = 1024 * 1024
    p = _archive(tmp_path, _hdr("././@LongLink", size, flag), _pad(b"a" * size))
    with pytest.raises(ArchiveRejected):
        _read(p)


@pytest.mark.parametrize("kwargs,match", [
    ({"typeflag": b"S"}, "unsupported entry type"),          # GNU sparse
    ({"typeflag": b"Z"}, "unsupported entry type"),
    ({"size_field": b"\x80" + b"\0" * 10 + b"\x01"}, "base-256"),
    ({"bad_checksum": True}, "checksum"),
    ({"size_field": b"12345678x01\0"}, "malformed"),
])
def test_unsupported_headers_rejected(tmp_path, kwargs, match):
    p = _archive(tmp_path, _hdr(PREFIX + "f.txt", 0, **kwargs))
    with pytest.raises(ArchiveRejected, match=match):
        _read(p)


def test_pax_sparse_rejected(tmp_path):
    rec = b"GNU.sparse.major=1\n"
    rec = f"{len(rec) + 3} ".encode() + rec
    p = _archive(tmp_path, _hdr("pax", len(rec), b"x"), _pad(rec), _hdr(PREFIX + "f", 0))
    with pytest.raises(ArchiveRejected, match="sparse"):
        _read(p)


def test_truncated_archive_rejected(tmp_path):
    p = tmp_path / "t.tar.gz"
    p.write_bytes(gzip.compress(_hdr(PREFIX + "f.csv", 5000) + b"abc"))
    with pytest.raises(ArchiveRejected, match="truncated"):
        _read(p)


def test_data_on_non_regular_entries_counts_against_stream_cap(tmp_path):
    size = 4 * 1024 * 1024
    p = _archive(tmp_path, _hdr(PREFIX + "link", size, b"2"), _pad(b"\0" * size))
    with pytest.raises(LimitExceeded):
        _read(p, Limits(max_extracted_bytes=1024 * 1024, max_entries=10))


def test_long_pax_paths_still_supported(tmp_path):
    name = "d/" * 80 + "results.csv"
    p = make_tar(tmp_path / "long.tar.gz", [{"name": name, "data": "a,accuracy\n1,0.5\n"}])
    assert name in _read(p).contents
