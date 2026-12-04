# Run the full MAIRA app in a local VM (VirtualBox or VMware)

This guide installs and runs the **complete** hosted analyzer (`maira_hosted/`: FastAPI
service, browser UI, isolated scan workers, workspace save/restore) inside a Linux
virtual machine on your own computer.

**There is no prebuilt VM image.** You create an ordinary Ubuntu VM and install MAIRA in
it with the commands below. Nothing here downloads a ready-made appliance.

MAIRA **analyzes** repositories: it downloads a public GitHub snapshot and reads its
files. It never executes repository code, installs its dependencies, runs notebooks or
loads model files. The VM is a clean, reproducible place to run the app, not a sandbox
that MAIRA needs for running untrusted code.

## What was tested

Tested on 2026-12-04 in a clean `ubuntu:24.04` userland (Ubuntu 24.04.5 LTS, Python
3.12.3) under podman. That covered the guest commands in Option B below (install, start,
UI, a real scan of `DLR-RM/rl-baselines3-zoo` in 4 s, stop). Separately, it covered the
`Dockerfile.hosted` image used by Option A, with the same run flags (image 208 MB, same
scan in 4 s, clean stop).

**Not tested:** an actual VirtualBox or VMware VM, the VM networking steps, and Ubuntu's
own `docker.io` daemon (the image was tested with podman). The networking steps below
follow the official manuals linked next to them.

## 1. Requirements

| | Recommended | Why |
|---|---|---|
| Hypervisor | VirtualBox 7.2 (GPL v3) or VMware Workstation Pro / Fusion Pro (no charge for all use since March 2025) | [VirtualBox downloads](https://www.virtualbox.org/wiki/Downloads), [VMware desktop hypervisor FAQ](https://www.vmware.com/docs/desktop-hypervisor-faqs) |
| Guest OS | Ubuntu Server 24.04 LTS, 64-bit | Ships Python 3.12, which `requirements-hosted.txt` needs (numpy 2.5 requires ≥ 3.12). The scan isolation needs Linux |
| vCPUs | 2 | The app runs up to 2 scans at once (`MAIRA_MAX_CONCURRENT_JOBS=2`), one process each |
| Memory | 4 GB (minimum about 2 GB with `MAIRA_MAX_CONCURRENT_JOBS=1`) | Ubuntu's ISO install needs at least 1.5 GB ([system requirements](https://documentation.ubuntu.com/server/reference/installation/system-requirements)). Each scan worker is capped at 1 GiB of address space, and the documented container limit is 2560 MB. Actual use is far lower: two concurrent scans peaked at 121 MB in testing |
| Disk | 20 GB | Ubuntu itself, plus Docker and the 208 MB image (Option A) or a 100 MB Python environment (Option B), plus up to 60 MB of temporary download per running scan |
| Network | NAT (the default), with outbound HTTPS | Scans reach `api.github.com` and `codeload.github.com` only. Don't use bridged networking, which would expose the app to your LAN |
| Host | 64-bit CPU with virtualization enabled in firmware, about 6 GB free RAM | To give the VM 4 GB |

## 2. Create the VM and install Ubuntu

1. Download the Ubuntu Server 24.04 LTS ISO from <https://ubuntu.com/download/server>.
2. Create a VM with 2 vCPUs, 4 GB memory, a 20 GB disk and one **NAT** network adapter,
   and attach the ISO.
3. Install Ubuntu Server with the defaults. Create your user. Optionally tick
   "Install OpenSSH server" so you can paste commands from the host.
4. Log in and update: `sudo apt update && sudo apt -y upgrade`, then reboot if asked.

## 3. Install and start MAIRA (pick one option, inside the VM)

### Option A: container (recommended; same image and hardening as a server deployment)

```bash
sudo apt install -y docker.io docker-buildx git
git clone https://github.com/Surya97141/gbmMAIRA
cd gbmMAIRA
sudo docker build -f Dockerfile.hosted -t maira-hosted .
sudo docker run -d --name maira \
  --read-only --tmpfs /tmp:size=256m --cap-drop ALL \
  --security-opt no-new-privileges --pids-limit 128 --memory 2560m --cpus 2 \
  -p 8000:8000 maira-hosted
sudo docker logs -f maira      # Ctrl+C stops following the log, not the app
```

The image contains only `maira_hosted/` and its pinned dependencies. AI is off because
the image has no AI SDK and no key is set.

### Option B: Python virtual environment (no Docker)

```bash
sudo apt install -y python3-venv git
git clone https://github.com/Surya97141/gbmMAIRA
cd gbmMAIRA
python3 -m venv .venv-hosted
. .venv-hosted/bin/activate
pip install -r requirements-hosted.txt
uvicorn maira_hosted.app:create_app --factory --no-proxy-headers --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` is needed so the VM's NAT port forward can reach the app. With a NAT
adapter, only your host can reach it (step 4). Keep `--no-proxy-headers`: the app reads
client IPs itself (`docs/HOSTED.md`). Option B keeps the per-scan worker limits but lacks
the extra container layer of Option A.

Either way, check that it is up from inside the VM:

```bash
curl -s http://127.0.0.1:8000/api/config
# expect "scanning_available":true and "ai_available":false
```

## 4. Open the UI from your host's browser

**VirtualBox (NAT).** Forward a host port to the guest, bound to the host's loopback
address so other machines can't reach it. With the VM powered off, run this on the host
(the form comes from the [VirtualBox manual, NAT port forwarding](https://www.virtualbox.org/manual/ch06.html)):

```bash
VBoxManage modifyvm "MAIRA" --natpf1 "maira,tcp,127.0.0.1,8000,,8000"
```

Use your VM's name in place of `MAIRA`. Or, in the GUI: the VM's **Settings → Network**,
the NAT adapter's **Port Forwarding** editor, a rule with protocol TCP, host IP
`127.0.0.1`, host port 8000 and guest port 8000. Then open <http://127.0.0.1:8000> on
the host.

**VMware Workstation / Fusion (NAT).** Find the guest's address inside the VM with
`ip -4 addr show`. On NAT the host can usually open `http://<guest-ip>:8000` directly. If
it can't, add a NAT port forward in Workstation's **Virtual Network Editor → NAT
Settings** ([Broadcom KB 308774](https://knowledge.broadcom.com/external/article/308774/configuring-a-web-server-on-a-virtual-ma.html)).
That forward is reachable through the host's address, so your host firewall then
decides who else can connect.

## 5. Try it

Paste `https://github.com/DLR-RM/rl-baselines3-zoo` (a public reinforcement-learning
repository) and choose **Analyze repository**. The report shows the project type with the
files behind it, reproducibility checks with what was found and where it searched, gaps
and next steps. Add notes and use **Download workspace** to keep it. Restore the file later
under **Or restore a saved analysis**: the file is read in the browser and nothing is
re-scanned.

**Rate limits.** Every request from your host arrives through the VM's NAT, so the app
sees them all from one address. The default limit is 5 analyses per hour per client.
For a VM that only you can reach, you may raise it:
* Option A: add `-e MAIRA_JOBS_PER_CLIENT_PER_HOUR=30` to `docker run`, after removing
  the old container.
* Option B: run `MAIRA_JOBS_PER_CLIENT_PER_HOUR=30 uvicorn …`.

Other settings are listed in [HOSTED.md](HOSTED.md#environment-variables).

## 6. Stop, restart, remove

| | Option A (container) | Option B (Python) |
|---|---|---|
| Stop | `sudo docker stop maira` | `Ctrl+C` in the terminal running uvicorn, then `deactivate` |
| Start again | `sudo docker start maira` | `. .venv-hosted/bin/activate` and the same `uvicorn` command |
| Remove | `sudo docker rm maira && sudo docker rmi maira-hosted` | `rm -rf .venv-hosted` |
| Update to the latest code | `git pull`, rebuild, `docker rm` the old container, `docker run` again | `git pull`, `pip install -r requirements-hosted.txt`, restart |

Then shut the VM down from the hypervisor or with `sudo poweroff`.

Reports exist only in the app's memory, for up to 1 hour, and disappear when the app
stops. Download the workspace file to keep one.

## Troubleshooting

* **`"scanning_available": false`.** The app isn't running on Linux, or it couldn't
  apply per-scan limits. It refuses to scan unisolated.
* **`repo_not_accessible` / `upstream_error`.** Check that the VM has internet access
  (`curl -sI https://api.github.com`). Unauthenticated GitHub API calls are limited to
  60 per hour per IP. An optional token with no scopes (`MAIRA_GITHUB_TOKEN`) raises
  that.
* **`Too many analyses from this client`.** See rate limits in step 5.
* **Browser can't connect.** Check the port forward (VirtualBox), the guest IP (VMware),
  and that the app listens on `0.0.0.0:8000` (`ss -ltn` in the VM).
