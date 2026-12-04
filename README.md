# Setup instructions
Clone this repository with the `--recurse-submodules` flag

See [README.upstream.md](README.upstream.md) for the original project documentation.

## Build

```bash
docker compose build
```

This builds both services:
`dngaussian` for training and MiDaS/DAV2, and `depthpro` for Depth Pro 2.
To build only one, use `docker compose build dngaussian` or
`docker compose build depthpro`.

The PyTorch base image uses Ubuntu 22.04, PyTorch 2.7.1, and CUDA 12.8.
The default build targets RTX 30-, 40-,
and 50-series targets:

```bash
docker compose build
```

## Dataset

Download the [LLFF dataset](https://drive.google.com/file/d/11PhkBXZZNYTD2emdG1awALlhCnkq7aN-/view?usp=drive_link), extract it and put it under `data/llff/`

You can also download the dataset with depth maps and COLMAP triangulation pre-computed [here](https://drive.google.com/file/d/10xFSuK3Tr51LdpKjU4yhW6FyqGUKCTrm/view?usp=sharing) and skip to the `Train and Evaluate` section directly.
## Generate depth maps

### MiDaS DPT Hybrid (default)

```bash
docker compose run --rm dngaussian \
  python dpt/get_depth_map_for_llff_dtu.py --root_path data/llff --benchmark LLFF
```

Output: `data/llff/<scene>/depth_maps/`.

### Depth Anything V2 Large

Place `depth_anything_v2_vitl.pth` in
`submodules/depth-anything-v2/checkpoints/`. Download it [here](https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pt) if needed.

Generate maps for all scenes:

```bash
docker compose run --rm dngaussian python scripts/generate_dav2_depth.py
```

Output: `data/llff/<scene>/depth-maps-DAV2/`.

### Depth Pro 2

Generate maps for Fern, or omit the scene path to process all LLFF scenes:

```bash
docker compose run --rm depthpro python scripts/generate_depth_pro_depth.py data/llff/fern
```

Output: `data/llff/<scene>/depth-maps-DepthPro/

## Prepare COLMAP triangulation

From `MVPProj`, run this in Windows Command Prompt to triangulate Fern's three training views with their supplied camera poses.

```bash
docker compose run --rm dngaussian python scripts/triangulate_llff.py data/llff/fern data/llff/fern/3_views --colmap path/to/colmap
```

To do this for all scenes:
```bash
for scene in fern flower fortress horns leaves orchids room trex; do
  docker compose run --rm dngaussian python scripts/triangulate_llff.py \
  "data/llff/$scene" "data/llff/$scene/3_views" --colmap path/to/colmap
done
```

Each model is saved in `data/llff/<scene>/6_views/triangulated`. The default is three views.

## Train and Evaluate

Generate the corresponding depth maps first. To Train fern with DPT, run:

```bash
docker compose run --rm dngaussian \
  bash scripts/run_llff.sh data/llff/fern output/llff/fern/default 0
```

Using the `--dav2` flag will run the training using the Depth Anything V2 depth maps instead.

You can use this to run default MiDaS DPT for all scenes:

```bash
for scene in fern flower fortress horns leaves orchids room trex; do
  docker compose run --rm dngaussian bash scripts/run_llff.sh \
    "data/llff/$scene" "output/llff/$scene/<default|dav2>" 0 (--dav2) || break 2
done
```

