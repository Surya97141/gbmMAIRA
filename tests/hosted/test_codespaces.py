"""The Codespaces setup (.devcontainer/) runs the same app as the image, privately, AI off.

* devcontainer.json installs only requirements-hosted.txt and forwards the app's port.
* start-maira.sh uses the Dockerfile.hosted uvicorn flags, bound to 127.0.0.1.
* Nothing in it configures AI, trusted proxies or a public port.
* The landing page's Codespaces link points at this repository.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DC = ROOT / ".devcontainer"
CONFIG = json.loads((DC / "devcontainer.json").read_text())
SCRIPT = (DC / "start-maira.sh").read_text()
DOCKERFILE = (ROOT / "Dockerfile.hosted").read_text()


def _dockerfile_cmd() -> list[str]:
    m = re.search(r'CMD \["uvicorn",(.*?)\]', DOCKERFILE, re.S)
    assert m
    return ["uvicorn"] + json.loads("[" + m.group(1).replace("\\\n", " ") + "]")


def _script_cmd() -> list[str]:
    m = re.search(r"(?m)^exec python -m (uvicorn .*?)(?<!\\)$", SCRIPT, re.S)
    assert m, "exec python -m uvicorn ... not found"
    return shlex.split(m.group(1).replace("\\\n", " "))


def _flag_value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_python_matches_the_hosted_image():
    image_py = re.search(r"FROM python:(\d+\.\d+)", DOCKERFILE).group(1)
    assert re.fullmatch(rf"mcr\.microsoft\.com/devcontainers/python:1-{re.escape(image_py)}-\w+",
                        CONFIG["image"])


def test_installs_only_the_hosted_requirements():
    assert CONFIG["postCreateCommand"] == \
        "python -m pip install --no-cache-dir -r requirements-hosted.txt"
    assert "anthropic" not in json.dumps(CONFIG) and "groq" not in json.dumps(CONFIG)


def test_start_script_uses_the_image_flags_on_localhost():
    image, script = _dockerfile_cmd(), _script_cmd()
    assert _flag_value(script, "--host") == "127.0.0.1"
    image_rest = [a for i, a in enumerate(image) if a != "--host" and image[i - 1] != "--host"]
    script_rest = [a for i, a in enumerate(script) if a != "--host" and script[i - 1] != "--host"]
    assert script_rest == image_rest
    assert "--no-proxy-headers" in script and "--proxy-headers" not in script


def test_forwarded_port_matches_the_app():
    port = int(_flag_value(_script_cmd(), "--port"))
    assert CONFIG["forwardPorts"] == [port]
    assert set(CONFIG["portsAttributes"]) == {str(port)}
    # Visibility is never made public from the repository: Codespaces keeps it private.
    assert "public" not in json.dumps(CONFIG).lower()
    assert CONFIG["postAttachCommand"] == "bash .devcontainer/start-maira.sh"


@pytest.mark.parametrize("text", [json.dumps(CONFIG), SCRIPT])
def test_no_ai_keys_or_trusted_proxies(text):
    assert "MAIRA_AI" not in text and "_API_KEY" not in text
    assert "MAIRA_TRUSTED_PROXIES" not in text


def test_env_vars_are_documented_app_settings():
    docs = (ROOT / "docs" / "HOSTED.md").read_text()
    env = CONFIG.get("containerEnv", {})
    assert env and all(k.startswith("MAIRA_") and k in docs for k in env)


def test_landing_page_codespaces_link_targets_this_repository():
    src = (ROOT / "site" / "build_site.py").read_text()
    m = re.search(r'CODESPACES_URL = "https://codespaces\.new/([^/?"]+/[^/?"]+)\?quickstart=1"', src)
    source = re.search(r'SOURCE = "https://github\.com/([^"]+)"', src)
    assert m and source and m.group(1) == source.group(1)
