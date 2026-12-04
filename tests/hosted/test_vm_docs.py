"""The README's two reviewer paths and docs/VM_SETUP.md stay accurate.

* README puts "Try MAIRA" near the top with both paths and the right links.
* The VM guide's commands match Dockerfile.hosted, the app and docs/HOSTED.md.
* No prebuilt VM image is promised.
* Every local link and #anchor in the docs and the landing page resolves.
"""

from __future__ import annotations

import re
from dataclasses import fields
from pathlib import Path

import pytest

from maira_hosted.config import Limits

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text()
VM = (ROOT / "docs" / "VM_SETUP.md").read_text()
HOSTED = (ROOT / "docs" / "HOSTED.md").read_text()
DOCKERFILE = (ROOT / "Dockerfile.hosted").read_text()
APP = (ROOT / "maira_hosted" / "app.py").read_text()
REPO_URL = "https://github.com/Surya97141/gbmMAIRA"


def _flags(cmd: str) -> set[str]:
    return set(re.findall(r"--[a-z-]+(?:[ =][^\s\\-][^\s\\]*)?", cmd))


def _docker_run(text: str) -> str:
    m = re.search(r"docker run -d --name maira .*?maira-hosted", text, re.S)
    assert m, "docker run command not found"
    return m.group(0)


def test_try_maira_is_near_the_top_with_both_paths():
    headings = re.findall(r"(?m)^## (.+)$", README)
    assert headings[0] == "Try MAIRA"
    section = README[README.index("## Try MAIRA"):README.index("\n## ", README.index("## Try MAIRA") + 1)]
    assert "### Quick online demo" in section and "### Run the full app locally in a VM" in section
    assert "docs/VM_SETUP.md" in section and "docs/DEMO_HOSTING.md" in section
    assert "never executes" in section
    assert "no prebuilt VM image" in section.replace("**", "")


def test_vm_guide_promises_no_appliance():
    assert "There is no prebuilt VM image." in VM.replace("**", "")
    assert not re.search(r"\]\([^)]*\.(?:ova|ovf|vmdk|vmx|vdi|box|qcow2)\)", VM + README, re.I)


def test_vm_docker_run_keeps_the_documented_hardening():
    hosted_run = re.search(r"docker run (--read-only.*?)-p 8000:8000", HOSTED, re.S).group(1)
    required = _flags(hosted_run)
    assert required >= {"--read-only", "--cap-drop ALL", "--security-opt no-new-privileges"}
    for doc in (VM, README):
        run = _docker_run(doc)
        assert required <= _flags(run), required - _flags(run)
        assert "-p 8000:8000" in run


def test_vm_commands_match_the_image_and_app():
    cmd = DOCKERFILE[DOCKERFILE.index('CMD ["uvicorn"'):]
    assert '"--port", "8000"' in cmd and '"--no-proxy-headers"' in cmd
    assert ("uvicorn maira_hosted.app:create_app --factory --no-proxy-headers "
            "--host 0.0.0.0 --port 8000") in VM
    assert "sudo docker build -f Dockerfile.hosted -t maira-hosted ." in VM
    assert f"git clone {REPO_URL}" in VM
    assert "Python >= 3.12" in (ROOT / "requirements-hosted.txt").read_text()
    assert "Ubuntu Server 24.04" in VM and "Python 3.12" in VM


def test_vm_resource_guidance_matches_code_defaults():
    assert Limits().worker_memory_mb == 1024 and "1 GiB of address space" in VM
    assert '"MAIRA_MAX_CONCURRENT_JOBS", "2"' in APP and "MAIRA_MAX_CONCURRENT_JOBS=2" in VM
    assert "--memory 2560m" in HOSTED and "2560 MB" in VM
    assert Limits().max_download_bytes == 60 * 1024 * 1024 and "60 MB" in VM
    assert '"MAIRA_JOBS_PER_CLIENT_PER_HOUR", "5"' in APP and "5 analyses per hour" in VM


def test_env_vars_in_vm_guide_are_documented():
    known = {f"MAIRA_{f.name.upper()}" for f in fields(Limits)} | set(
        re.findall(r"\| `(MAIRA_[A-Z_]+)`", HOSTED))
    used = set(re.findall(r"MAIRA_[A-Z_]+", VM))
    assert used and used <= known, used - known


# Links: local files and GitHub-style heading anchors must exist.

def _slug(heading: str) -> str:
    text = re.sub(r"[`*_]|\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", text))


def _anchors(path: Path) -> set[str]:
    return {_slug(h) for h in re.findall(r"(?m)^#{1,6} (.+)$", path.read_text())}


def _check(target: Path, anchor: str | None, where: str) -> None:
    assert target.exists(), f"{where}: missing {target.relative_to(ROOT)}"
    if anchor:
        assert anchor in _anchors(target), f"{where}: no #{anchor} in {target.name}"


@pytest.mark.parametrize("doc", ["README.md", "docs/VM_SETUP.md", "docs/DEMO_HOSTING.md",
                                 "docs/HOSTED.md"])
def test_markdown_local_links_resolve(doc):
    path = ROOT / doc
    for link in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
        if re.match(r"[a-z]+:", link):
            continue
        file_part, _, anchor = link.partition("#")
        target = (path.parent / file_part).resolve() if file_part else path
        _check(target, anchor or None, f"{doc} -> {link}")


def test_landing_page_repository_links_resolve():
    site_sources = (ROOT / "site" / "index.html").read_text() + \
        (ROOT / "site" / "build_site.py").read_text()
    links = re.findall(rf'{re.escape(REPO_URL)}(?:\{{?\}}?)?([^"\s<)]*)', site_sources)
    links += re.findall(r'\{SOURCE\}([^"\s<)]*)', site_sources)
    assert links
    for rest in links:
        rest = rest.lstrip("}")
        path_part, _, anchor = rest.partition("#")
        if path_part.startswith("/blob/main/"):
            target = ROOT / path_part[len("/blob/main/"):]
        elif path_part.startswith("/tree/main/"):
            target = ROOT / path_part[len("/tree/main/"):]
        else:
            assert path_part in ("", "/"), rest
            target = ROOT / "README.md"
        _check(target, anchor or None, f"site -> {rest}")
