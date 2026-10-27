# M0 setup: WSL2 dev environment

**Goal:** everything runs in WSL2 Ubuntu. That gives Linux DataLoader semantics (`fork`), the ability to drop the page cache, and fast ext4 I/O. **Done when** `make check` prints all OK, Dagster materializes `nuscenes_tables`, and the devkit tutorial runs.

## 1. GPU in WSL
- Update the **Windows** NVIDIA driver (Game Ready or Studio, any recent one). WSL gets CUDA through it. **Don't install a Linux NVIDIA driver inside WSL.**
- In PowerShell: `wsl --update`, then `wsl -d Ubuntu`.
- In Ubuntu: `nvidia-smi` should list the RTX 3060.

## 2. Give WSL a fixed memory size (it matters for the benchmark)
By default WSL2 gets 50% of host RAM (~8 GB here). The page cache, and so your cold vs warm results, depend on this number. Pin it, and record it in the benchmark README. Create `C:\Users\paull\.wslconfig`:

```ini
[wsl2]
memory=12GB
processors=8
```

Then run `wsl --shutdown` from PowerShell. With 12 GB of VM memory, the ~32 GB scaled benchmark dataset is still more than 2× the cache.

## 3. Base tools (in Ubuntu)
```bash
sudo apt update && sudo apt install -y build-essential git make curl
curl -LsSf https://astral.sh/uv/install.sh | sh
exec $SHELL
```

## 4. Docker
Docker Desktop → Settings → Resources → WSL integration → enable **Ubuntu**. Check from Ubuntu with `docker run --rm hello-world`.

## 5. Move the repo into WSL
The repo was scaffolded at `C:\Users\paull\Documents\projects\autodrive-pipeline`. Working from `/mnt/c` is slow (9P file sharing), so make the WSL copy the real one:

```bash
git clone /mnt/c/Users/paull/Documents/projects/autodrive-pipeline ~/autodrive-pipeline
cd ~/autodrive-pipeline
```

Once you've created a GitHub repo, push from here and stop using the Windows copy. In an editor, open `\\wsl$\Ubuntu\home\<you>\autodrive-pipeline` as the session folder. In VS Code, run `code .` from Ubuntu (needs the WSL extension).

## 6. nuScenes-mini
1. Register at nuscenes.org and accept the terms (CC BY-NC-SA 4.0). Download **Full dataset (v1.0) → Mini** (`v1.0-mini.tgz`, ~4 GB). You do this step yourself.
2. Extract it on the WSL filesystem:
   ```bash
   mkdir -p ~/data/nuscenes ~/data/autodrive-out
   tar -xzf /mnt/c/Users/paull/Downloads/v1.0-mini.tgz -C ~/data/nuscenes
   ls ~/data/nuscenes   # maps  samples  sweeps  v1.0-mini
   ```

## 7. Configure and install
```bash
cp .env.example .env      # set NUSCENES_ROOT and DATA_OUT to your /home paths
make setup                # uv sync --all-groups (pulls CUDA torch on Linux)
make s3-up                # local S3 (SeaweedFS) on :8333 + bucket
make check
make test
```

## 8. Smoke-test the stack
- `make dagster`, open http://localhost:3000, and materialize everything (or run `make ingest`). The `raw/scene` asset should show 10 rows and `raw/sample` 404.
- Devkit tutorial: download `python-sdk/tutorials/nuscenes_tutorial.ipynb` from `nutonomy/nuscenes-devkit` into `docs/notes/`. Start Jupyter with `make devkit-notebook` (an isolated env with the devkit, which can't share the project env because it pins `numpy<2`). In the first cell, change `dataroot` to your `NUSCENES_ROOT`, then run it all. Pay attention to `render_pointcloud_in_image`, since it's what you'll re-derive in M1.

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

```bash
# profile a DataLoader worker (M2)
uv run py-spy record -o worker.speedscope.json --format speedscope --pid <worker-pid>
```

## Troubleshooting
- **`torch.cuda.is_available()` is False:** check `nvidia-smi` works in WSL first, and that `uv.lock` resolved torch from the `pytorch-cu130` index (`uv tree | grep torch`). CUDA 13 wheels need Windows driver >= 580 (`nvidia-smi` shows the version). If yours is older, update it, or change `cu130` to `cu128` in `pyproject.toml` (that caps torch at 2.11).
- **Why isn't nuscenes-devkit installed?** It pins `numpy<2`, and current pyarrow and Lance need NumPy 2 (pyarrow doesn't declare that, so the clash only shows up at import). The devkit runs in an isolated uv env instead: `make devkit-notebook`.
