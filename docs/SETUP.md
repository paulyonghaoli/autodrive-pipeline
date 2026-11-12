# M0 setup: WSL2 dev environment

**Goal:** everything runs in WSL2 Ubuntu. That gives Linux DataLoader semantics (`fork`), the ability to drop the page cache, and fast ext4 I/O. **Done when** `make check` prints all OK, `make ingest` (or Dagster) materializes `nuscenes_raw` and the dbt models, and the devkit tutorial runs.

## 1. GPU in WSL
- Update the **Windows** NVIDIA driver (Game Ready or Studio, any recent one). WSL gets CUDA through it. **Don't install a Linux NVIDIA driver inside WSL.**
- In PowerShell: `wsl --update`, then `wsl -l -v` to see your distro's name (e.g. `Ubuntu-24.04`) and `wsl -d <name>`. Install one with `wsl --install -d Ubuntu-24.04` if you have none.
- In Ubuntu: `nvidia-smi` should list your GPU and a driver version >= 580 (CUDA 13 wheels need it; see Troubleshooting). The results in `docs/results/` were measured on an RTX 5090 Laptop GPU (24 GB).

## 2. Give WSL a fixed memory size (it matters for the benchmark)
By default WSL2 gets 50% of host RAM. Pin it, so every benchmark result is recorded against a known number. `%UserProfile%\.wslconfig` (e.g. `C:\Users\<you>\.wslconfig`):

```ini
[wsl2]
memory=32GB      # about half your host RAM; the results here used 32 GB on a 64 GB host
processors=16    # optional; the results here used 16
```

Then run `wsl --shutdown` from PowerShell. With `processors=16` the VM has 16 CPUs (`nproc` = 16); without it WSL gives the VM every host thread. The worker-scaling suite tops out at 8 workers, so 16 leaves headroom for the main process and decode threads.

**Machines.** Results before 2026-10-29 came from the first laptop (i7-12700H, 20 threads, 15.7 GB RAM, RTX 3060 6 GB, 8 GB VM). There a 12 GB VM made Windows page the VM's own memory out to its pagefile (10.3 GB committed, 3.6 GB in RAM), so "cached" reads ran at disk speed; that's also why M2 measures cold reads (see "Commands you'll need later"). The current laptop is a Ryzen 9 9955HX (16 cores / 32 threads), 64 GB RAM and an RTX 5090 Laptop GPU (24 GB) with a 32 GB, 16-CPU VM. Re-run M2 baselines here rather than mixing numbers across machines; `bench.run` records VM memory with every result.

## 3. Base tools (in Ubuntu)
```bash
sudo apt update && sudo apt install -y build-essential git make curl
curl -LsSf https://astral.sh/uv/install.sh | sh
exec $SHELL
```
uv installs the pinned Python (3.11) on the first `uv sync`; no system Python is needed.

## 4. Docker
Docker is only needed for the local S3 store (`make s3-up`), which only M2's storage suite uses. Install Docker Desktop on Windows, then Settings → Resources → WSL integration → enable your distro. Check from Ubuntu with `docker run --rm hello-world`. Without Docker everything else works, and `make check` reports the s3 line as FAIL.

## 5. Clone the repo inside WSL
Working from `/mnt/c` is slow (9P file sharing), so the repo lives on the WSL filesystem:

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/paulyonghaoli/autodrive-pipeline.git
cd autodrive-pipeline
```

In an editor, open `\\wsl.localhost\<distro>\home\<you>\projects\autodrive-pipeline` (`wsl -l -v` lists the distro name) as the session folder. In VS Code, run `code .` from Ubuntu (needs the WSL extension).

## 6. nuScenes-mini
1. Register at nuscenes.org and accept the terms (CC BY-NC-SA 4.0). Download **Full dataset (v1.0) → Mini** (`v1.0-mini.tgz`, ~4 GB). You do this step yourself.
2. Extract it on the WSL filesystem:
   ```bash
   mkdir -p ~/data/nuscenes ~/data/autodrive-out
   tar -xzf /mnt/c/Users/<your Windows user>/Downloads/v1.0-mini.tgz -C ~/data/nuscenes
   ls ~/data/nuscenes   # maps  samples  sweeps  v1.0-mini
   ```

## 6b. Full nuScenes trainval (from M3)
1. Register on nuscenes.org and accept the terms (you do this). The download links behind the site's buttons are plain public URLs, listed in `scripts/trainval_urls.txt` (meta + 10 blobs, 314 GB). Fetch them from WSL, a couple at a time with resume, rather than all at once in a browser (ten in parallel saturated a home connection and stalled at 87 GB):
   ```bash
   scripts/download_trainval.sh scripts/trainval_urls.txt /mnt/c/Users/<you>/Downloads 2 20M   # 2 at a time, 20 MB/s each
   ```
   Measured: 3 h 21 min for the blobs (~26 MB/s average), three connection resets, all retried automatically.
2. Extract on the WSL filesystem, keeping mini where it is. Only `samples/` (keyframes, all sensors) and `sweeps/LIDAR_TOP` are used; skipping camera and radar sweeps saves most of the space:
   ```bash
   scripts/extract_trainval.sh /mnt/c/Users/<you>/Downloads ~/data/nuscenes-trainval
   ```
   It extracts each blob as soon as its download is complete (safe to re-run; finished blobs are skipped) and checks file counts against `sample_data.json` at the end.
3. Switch datasets through `.env`, not the shell: the Dagster CLI loads `./.env` and its values beat exported variables (a run "on trainval" silently re-ingested mini that way). Keep one file per dataset and point `.env` at the one you want:
   After §7 (you need a working mini `.env` first):
   ```bash
   cp .env .env.mini
   sed -e "s|^NUSCENES_ROOT=.*|NUSCENES_ROOT=$HOME/data/nuscenes-trainval|" \
       -e 's|^NUSCENES_VERSION=.*|NUSCENES_VERSION=v1.0-trainval|' \
       -e "s|^DUCKDB_PATH=.*|DUCKDB_PATH=$HOME/data/autodrive-out/trainval.duckdb|" .env.mini > .env.trainval
   ln -sf .env.trainval .env    # back to mini: ln -sf .env.mini .env
   ```
   Each dataset gets its own DuckDB file and dlt state; the detection index lands in `$DATA_OUT/detection/<duckdb file name>/`. Tests expect mini: switch back (`ln -sf .env.mini .env`) before `make test`, `make devkit-fixtures`, `make m1` or `make detect-overfit`.
4. Disk: the blobs land on C: (delete them once extraction reports "all expected files present"; we did, 2026-10-31). Deleting inside WSL frees space in its virtual disk, not on C:; compacting the vhdx (`wsl --shutdown`, then `Optimize-VHD` or diskpart's `compact vdisk`) gives it back to Windows; the extracted subset and the detection set go on the WSL disk. Check `df -h ~` first.

## 7. Configure and install
```bash
sed "s|/home/you|$HOME|" .env.example > .env   # NUSCENES_ROOT, DATA_OUT, DUCKDB_PATH -> your home
mkdir -p ~/data/autodrive-out
make setup                # uv sync --all-groups (pulls CUDA torch on Linux)
make s3-up                # local S3 (SeaweedFS) on :8333 + bucket; needs Docker (§4)
make check
make test
```
`make setup` builds a ~6.5 GB `.venv` (CUDA torch). `make check` is all OK only once nuScenes-mini is in place (§6) and the S3 store is up (§4). On a fresh clone, `make test` passes the tests that need no data and skips about 30 that do. Run `make m1`, then `make devkit-fixtures devkit-detection-fixtures` (both need mini; the second also rewrites the tracked `detect/splits.json`), and `make test` again to run the golden tests.

## 8. Smoke-test the stack
- `make dagster`, open http://localhost:3000, and materialize everything (or run `make ingest`). The `raw/scene` asset should show 10 rows and `raw/sample` 404.
- Devkit tutorial: download `python-sdk/tutorials/nuscenes_tutorial.ipynb` from `nutonomy/nuscenes-devkit` into `docs/notes/` (`*.ipynb` there is gitignored). Start Jupyter with `make devkit-notebook` (an isolated env with the devkit, which can't share the project env because it pins `numpy<2`). In the first cell, change `dataroot` to your `NUSCENES_ROOT`, then run it all. Pay attention to `render_pointcloud_in_image`, since it's what you'll re-derive in M1.

## Commands you'll need later
**Cold-cache benchmark runs (M2):** `bench.run --cache cold` drops the page cache before every run, which needs root. Allow exactly that one action without a password: a root-owned script plus a sudoers rule for it alone. Run this once in Ubuntu; it asks for your password:
```bash
printf '#!/bin/sh\nsync\necho 3 > /proc/sys/vm/drop_caches\n' | sudo tee /usr/local/sbin/drop-caches >/dev/null
sudo chmod 755 /usr/local/sbin/drop-caches
echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/drop-caches" | sudo tee /etc/sudoers.d/drop-caches >/dev/null
sudo chmod 440 /etc/sudoers.d/drop-caches
sudo -n /usr/local/sbin/drop-caches && echo "cold cache OK"
```
Undo with `sudo rm /etc/sudoers.d/drop-caches /usr/local/sbin/drop-caches`.

**Why a drop isn't enough on WSL2:** WSL's disk is one virtual-disk file on C:, and Windows caches that file too. `drop-caches` only empties Linux's cache, so the first GBs after a drop still came back at 1.5–2.1 GB/s from Windows' memory. `bench.run` therefore also streams `FLUSH_GB` of a filler file (`$DATA_OUT/flush/filler.bin`, created on first use) before each cold run. It's 48 GB on the current laptop: more than the ~32 GB Windows has left beside the VM. On another host, set `FLUSH_GB` in `bench/run.py` to more than (host RAM − VM memory), with that much free disk under `$DATA_OUT/flush`. `scripts/calibrate_flush.py` measures whether a flush changes re-read speed; here it doesn't (~8 GB/s either way, the NVMe's own speed), so the flush is sized to rule Windows' cache out rather than tuned from a measurement.

```bash
# profile a DataLoader worker (M2)
uv run py-spy record -o worker.speedscope.json --format speedscope --pid <worker-pid>
```

## Troubleshooting
- **`torch.cuda.is_available()` is False:** check `nvidia-smi` works in WSL first, and that `uv.lock` resolved torch from the `pytorch-cu130` index (`uv tree | grep torch`). CUDA 13 wheels need Windows driver >= 580 (`nvidia-smi` shows the version). If yours is older, update it, or change `cu130` to `cu128` in `pyproject.toml` (that caps torch at 2.11).
- **Why isn't nuscenes-devkit installed?** It pins `numpy<2`, and current pyarrow and Lance need NumPy 2 (pyarrow doesn't declare that, so the clash only shows up at import). The devkit runs in an isolated uv env instead: `make devkit-notebook`.
