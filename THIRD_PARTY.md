# Third-party components

DSNet depends on PyTorch, PyTorch Lightning, PyTorch3D, PyTorch Geometric,
PointOps, and a CUDA Chamfer-distance implementation. Each dependency remains
subject to its own upstream terms.

## Chamfer3D

`Chamfer3D/` is derived from
[ThibaultGROUEIX/ChamferDistancePytorch](https://github.com/ThibaultGROUEIX/ChamferDistancePytorch)
at commit `364c03c4ec5febc1e21068ffac362eca4a8f61d9`. It is distributed under the
MIT License. The required copyright and license text are included in
[`Chamfer3D/LICENSE`](Chamfer3D/LICENSE), and DSNet-specific changes are
described in [`Chamfer3D/README.md`](Chamfer3D/README.md).

## PointOps

`pointops/` is derived from
[POSTECH-CVLab/point-transformer](https://github.com/POSTECH-CVLab/point-transformer),
whose extension metadata identifies Hengshuang Zhao as the author. The upstream
repository did not declare a license when this release was prepared. No license
is granted or inferred for this directory. Provenance and local modifications
are documented in [`pointops/NOTICE.md`](pointops/NOTICE.md).

## Other dependencies

PyTorch, PyTorch Lightning, PyTorch3D, PyTorch Geometric, Torch Cluster, SciPy,
NumPy, pandas, torchvision, point-cloud-utils, TensorBoard, and tqdm are
installed separately and remain governed by their respective licenses.
