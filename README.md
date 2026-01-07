# Isaac Forklift CCTV (minimal headless)

## What runs where
- Server (NixOS + RTX 4090):
  - Docker container runs Isaac Sim headless
  - ZMQ REP: commands/reset/metrics on :5557
  - ZMQ PUB: JPEG camera frames on :5556
  - Writes only metrics + a few snapshots to a docker volume mounted at /out

- Local (Mac):
  - SSH tunnels ports 5556/5557
  - Runs controller loop in Python (reads frames, sends v/w)

## Server commands
From the repo root on the server:

Build:
  docker compose -f docker/compose.yml build

Run:
  RUN_ID=dev_run docker compose -f docker/compose.yml up

Stop:
  docker compose -f docker/compose.yml down

Inspect outputs (named volume):
  docker volume ls | grep isaac_out
  # Find container id:
  docker ps | grep isaac-forklift-cctv
  # Copy out:
  docker cp <container_id>:/out/dev_run ./dev_run_out

## Local commands
Install deps:
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r controller_local/requirements.txt

SSH tunnel:
  ssh -L 5556:localhost:5556 -L 5557:localhost:5557 user@server

Run controller:
  python controller_local/controller.py
