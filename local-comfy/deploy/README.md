# Where the sprite agent runs

Since 2026-12-13 `sprite_agent.py` runs on the GPU machine (`gpu-worker`), as the user `wilson`,
from a checkout of this repository at `/home/wilson/dev/the-cast`. Before that it ran on the
machine `wilson`, which retires. The paths in `repaint_cells.py` (`OUT`, `MANIFEST_DIR`) are the
same on both machines, so no code changed.

- Unit: `sprite-agent.service` in this folder, installed in `/etc/systemd/system/`.
- Settings: `/etc/sprite-agent.env` (root, mode 600), never in git.
- The editor's side: `AGENT_BASE` and `AGENT_TOKEN` in the app's variables file on the app host.
  The page loads images from `AGENT_BASE`, so that address must be one the browser can reach.
- Needs: `python3-numpy`, `python3-pil`, `ffmpeg`, and ComfyUI on port 8188 of the same machine.
- Packed atlases are in `/home/wilson/artifacts/cast-fighter/sprites` on the GPU machine.
  Extracted frames and repaints are in `/tmp` and do not survive a restart of the machine.
- New code: `git pull` in the checkout, then `sudo systemctl restart sprite-agent`.
