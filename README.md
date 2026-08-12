# DSNet

Official implementation of **Routing on Demand: DSNet for Efficient Progressive
Point Cloud Denoising**.

DSNet uses a normal-similarity noise discriminator and a reverse-monotonic
logarithmic decision function to route each local point-cloud patch through a
subset of four progressive denoising stages. Routes are re-evaluated between
stages, allowing cross-stage skipping while retaining multi-stage geometric
supervision.

> This repository is being prepared for the paper release. Model checkpoints,
> dataset links, the final citation, and the project license will be added after
> the corresponding release details are confirmed.

## Repository layout

```text
models/       DSNet, noise discriminator, and feature networks
datasets/     point-cloud and patch datasets
utils/        transforms, logging, and sampling utilities
Chamfer3D/    source for the Chamfer-distance CUDA extension
pointops/     source for the PointOps CUDA extension
train.py      progressive denoiser training
train_discriminator.py  noise-discriminator pretraining
test.py       inference and optional evaluation
evaluate.py   CD and point-to-mesh evaluation
```

The repository intentionally excludes datasets, checkpoints, generated results,
build artifacts, and internal documents.

## Environment

The code requires Linux, a CUDA-capable GPU, a CUDA toolkit compatible with the
installed PyTorch build, and Python 3.10. A representative installation is:

```bash
conda create -n dsnet python=3.10 -y
conda activate dsnet
pip install -r requirements.txt

cd pointops
python setup.py build_ext --inplace
cd ../Chamfer3D
python setup.py build_ext --inplace
cd ..
```

PyTorch3D and PyTorch Geometric must match the selected PyTorch and CUDA
versions. Follow their official installation matrices if a prebuilt wheel is
not available.

## Data

Synthetic PU-Net data is expected in the following layout:

```text
data/PUNet/pointclouds/
├── train/
│   ├── 10000_poisson/*.xyz
│   ├── 30000_poisson/*.xyz
│   └── 50000_poisson/*.xyz
└── test/
    └── 50000_poisson/*.xyz
```

Test inputs are directories of whitespace-delimited `.xyz` files. Kinect and
Paris-Rue-Madame inputs are supported by `test.py`; see `python test.py --help`
for dataset-specific path arguments. Dataset download URLs will be published
after redistribution terms are verified.

## Checkpoints

DSNet uses two checkpoints:

- the progressive denoiser passed with `--ckpt`;
- the pretrained noise discriminator passed with `--router_ckpt`.

They are deliberately not stored in Git. Download links and SHA256 checksums
will be added to this section when the release assets are finalized.

## Inference

```bash
python test.py \
  --ckpt checkpoints/dsnet.ckpt \
  --router_ckpt checkpoints/noise_discriminator.ckpt \
  --input_root data/examples \
  --output_root results \
  --dataset PUNet \
  --resolutions 50000_poisson \
  --noise_lvls 0.01
```

Use `--skip_evaluation` for inference without ground truth. Use
`--no-patch_stitching` to disable patch stitching.

## Training

The paper's default progressive depth is four stages (`--num_modules 4`):

```bash
python train.py \
  --dataset_root data \
  --dataset PUNet \
  --router_ckpt checkpoints/noise_discriminator.ckpt \
  --num_modules 4 \
  --devices 0
```

Pretrain the normal-similarity noise discriminator separately:

```bash
python train_discriminator.py --dataset_root data --dataset PUNet --devices 0
```

The exact paper configuration will be added with the checkpoint release.

## Citation

Citation metadata will be added after the paper record is public. Please cite
the paper title above in the meantime.

## License

The license for the DSNet-authored source has not yet been selected. Third-party
components retain their own terms and attribution:

- `Chamfer3D/` is distributed under its included
  [MIT License](Chamfer3D/LICENSE).
- `pointops/` has an upstream provenance notice but no declared upstream
  license; see [`pointops/NOTICE.md`](pointops/NOTICE.md).
- A consolidated dependency record is available in
  [`THIRD_PARTY.md`](THIRD_PARTY.md).
