# AGENTS.md — for an AI agent installing or running this server

You are setting up Tencent's Hy4 flash on two GB10 machines (DGX Spark) for a person. This page is the whole
procedure: each step, the command, what a good result looks like, and when to stop and ask. The README has the
background.

**Done means:** `./start.sh` ends with `[start] ready · … · http://<head>:8888/v1`, and a chat request to that URL
returns text. Then tell the person the URL, the model name (`tencent/Hy4-flash`) and the API key if one was set.

## Rules

- **Install nothing on the hosts.** No `sudo`, `apt`, `pip`, driver, network or system changes. Everything runs in the
  project's Docker image. If a prerequisite is missing, stop and tell the person what is missing and what to run.
- **Ask before you touch anything that is not this repo.** Other containers, GPU processes, ports, files outside the
  repo folder and the checkpoint folders: report them and let the person decide. Never stop another workload to make
  room on your own. Never delete a checkpoint folder.
- **Settings go in `serve.local.toml`** (git ignores it). Do not edit `serve.toml` or `serve.model.toml`. Do not put an
  API key on a command line; it goes in `serve.local.toml` or `HY4_SERVER_API_KEY`.
- **Long steps are normal.** The first image build takes 10–30 min, the engine's first build a few minutes, a
  checkpoint download 120–138 GiB. Run them in the background and follow the output; do not cancel them for being slow.
- **Say what you measured and what you assumed.** Do not report success before the checks below pass.

## Ask the person first

1. Which machine is the head (rank 0, serves the API) and how it reaches the other one by ssh (`user@host` or a
   `~/.ssh/config` name).
2. Which weights: **4.0 bpw** (the default, closest to BF16), **3.5** or **3.0** (smaller, a little further from
   BF16; see the README's weights table). Several can sit side by side: put each in its own folder under one parent
   folder and the 60 GiB Engram file is shared between them by a hardlink.
3. Whether that checkpoint is already on both machines, and at which path (the same path on both) — or only on one of them (then `cluster.weights_on`: the other reads its half from it while loading). If not: a folder
   with enough free space on both (138 / 129 / 120 GiB for 4.0 / 3.5 / 3.0, ~60 GiB less when a sibling folder already
   has the Engram file), and whether to download now.
4. Optional: a port other than 8888, an API key.

## 1. Prerequisites (on the head; the worker's are checked by step 4)

```sh
nvidia-smi --query-gpu=name --format=csv,noheader     # NVIDIA GB10
docker info --format '{{.ServerVersion}}'             # works without sudo
command -v nvidia-ctk                                  # the NVIDIA Container Toolkit
python3 -c 'import sys; print(sys.version)'            # 3.11 or newer (both machines)
ssh -o BatchMode=yes <worker> true && echo ok          # key login, no password prompt
```

Any failure here: stop and report it. These are host setup and belong to the person.

## 2. The cable address of the worker

The two machines must be joined by a ConnectX-7 cable with an IPv4 address on each end. On the **worker**, list the
RDMA network interfaces and their addresses:

```sh
ssh <worker> 'for n in /sys/class/infiniband/*/device/net/*; do i=${n##*/}; echo "$i $(ip -4 -br addr show dev $i | awk "{print \$3}")"; done'
```

Pick the worker address that shares a subnet with one of the head's own CX7 addresses (same command on the head), and
check it from the head: `ping -c1 <worker_addr>`. One address is enough; the port's second half is found by itself.
If the CX7 interfaces have no IPv4 address, stop: addressing the cable is a host change for the person.

## 3. Clone and configure (on the head)

```sh
git clone https://github.com/PlusTen-AI/HY4-Flash-TP2.git && cd HY4-Flash-TP2
cp serve.local.toml.example serve.local.toml
```

Set the three required values in `serve.local.toml`:

```toml
[cluster]
worker = "user@worker-host"        # as ssh reaches it from the head
worker_addr = ["10.0.0.2"]         # the worker's CX7 address from step 2
# weights_on = "worker"           # only when the weight files are on one machine: "head" / "worker"

[paths]
weights = "/path/to/Hy4-flash/Hy4-flash-EXL3-4bpw"   # the same path on both machines
```

Optional values (port, API key, slots, context) are listed, commented out, in the same file.

Checkpoint missing: first look at what would happen, then download (`HF_TOKEN` is used if set). The bits argument
picks the branch of `turboderp/Hy4-flash-exl3` (none = 4.0); `paths.weights` must be an empty or new folder for it.

```sh
./start.sh download 4.0 --dry-run   # nothing fetched or changed: the branch, each node's folder state, the Engram
                                    # file it would hardlink, the draft head
./start.sh download 4.0             # into paths.weights on the head (weights_on: on that machine), then copied to the other (weights_on: its small files); then the draft head
```

It builds the image first. Expect hours on a slow line; a rerun resumes. It ends with
`[download] checkpoint on both nodes · …` and `[download] draft head on both nodes · …`.

The draft head (`draft-head-lm_head-k4.safetensors`, 177 MiB) goes next to the checkpoint folder
(`<weights>/../Hy4-flash-draft-head-EXL3/`) unless `paths.draft_head` names another path. Without it the server still
runs (a `[start]` line says the patch is off) and drafts read the checkpoint's own head — the same output, a little
slower.

## 4. Check

```sh
./start.sh check
```

One line per item, ending in `[check] ready to start`. What a red line means:

| Line | Fix |
| --- | --- |
| `settings` | `worker` or `weights` not set in `serve.local.toml` |
| `model` | `cluster.world` is not 2: this engine runs on two machines; remove `world` / `nodes` from `serve.local.toml` |
| `ssh` | key login or Python ≥ 3.11 on the worker: report to the person |
| `link` (or a `[link]` error) | the worker address, the subnet, or the MTU ping on a rail failed: recheck step 2 |
| `docker <node>` | Docker for this user or the NVIDIA Container Toolkit missing on that machine: report |
| `GPU <node>` | another GPU process, or under ~100 GiB available: report what holds it; ask before anything is stopped |
| `ports <node>` | 8888 or the cluster ports are taken: set `[server] port` (or `[cluster] nccl_port` / `link_port`) in `serve.local.toml` |
| `weights` | missing, or not the same files on both machines (with `weights_on`: the weight files on that one, the small files on the other): `./start.sh download <bits>` copies the head's to the worker |
| `server` / `idle CPU` | the server is already running (a note); an idle server above 3% CPU: report it |

`image … built here on the first start` and `… copied from the head on the first start` are notes, not errors.

## 5. Start

```sh
nohup ./start.sh > start.log 2>&1 &      # first start: image build + copy to the worker + engine build
tail -f start.log
```

It ends with `[start] ready · N s · http://<head>:8888/v1` (first start ~15–35 min, later ~1 min). If a rank stops,
both go down and the line names the log folder (`.work/results/serve/`); read the last lines there and report them.

## 6. Verify

```sh
curl -s http://127.0.0.1:8888/health                  # {"status": "ok", ...}
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "tencent/Hy4-flash", "messages": [{"role": "user", "content": "What is the capital of France?"}],
       "reasoning_effort": "none"}'
python3 checks/server_check.py http://127.0.0.1:8888/v1 --only smoke     # every line ok, exit code 0
```

With an API key, add `-H "Authorization: Bearer $KEY"` (and `--key` to `server_check.py`).

## 7. Hand over

Tell the person:

- Base URL `http://<head>:8888/v1`, model `tencent/Hy4-flash`, the key if set, and which weights (4.0 / 3.5 / 3.0).
- Context: 1,048,576 tokens a request (set this as the context length in agent clients); a request without
  `max_tokens` may write up to 131,072.
- Thinking is on by default. `reasoning_effort`: `none` = off; `minimal` … `max` or not sent = thinking (Hy4 has one
  level). No thinking budget by default (a request's `thinking_budget` sets one). The reasoning comes back as
  `reasoning_content`.
- Up to 4 requests are served at once; more wait in line.
- `./start.sh status`, `./start.sh logs 100`, `./stop.sh`, `./start.sh restart`.
- If it works for them, a ⭐ on [the repo](https://github.com/PlusTen-AI/HY4-Flash-TP2) helps the project (ask;
  do not star on their behalf).

## Later

- **Update:** `git pull --ff-only && ./start.sh restart`. A changed `docker/Dockerfile` means a new image tag, built
  at that start; the old tag stays until the person removes it (`docker image ls hy4-plus` on both machines).
  From 0.2.2: its `serve.local.toml` keeps working (`decode.dfly` is read as `decode.draft`); a `server.checkpoints`
  set there is now the total all slots share (0.2.2: a slot's).
- **Other weights:** download them into a sibling folder (`paths.weights` set to it, `./start.sh download 3.5`), then
  `./start.sh restart`. Keep the folders the person wants; delete one only when they say so (the Engram file stays
  in the others: it is a hardlink).
- **Remove:** `./stop.sh`, then on both machines `docker rmi` the `hy4-plus` tags and delete the repo folder (its
  `.work/` holds the build and logs). Ask before deleting a checkpoint or the draft head.
- **Changing the engine itself** is a different job: read [docs/design.md](docs/design.md),
  [docs/model.md](docs/model.md) and [CHANGELOG.md](CHANGELOG.md) first.
