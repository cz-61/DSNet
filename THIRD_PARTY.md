# Third-party components

DSNet depends on PyTorch, PyTorch Lightning, PyTorch3D, PyTorch Geometric,
PointOps, and a CUDA Chamfer-distance implementation. Each dependency remains
subject to its upstream license.

The vendored `pointops/` extension identifies Hengshuang Zhao as its author and
is derived from the Point Transformer ecosystem. The archived experimental
source did not include an accompanying license file, and the upstream repository
inspected during release preparation did not expose one. Redistribution terms
must therefore be confirmed before the public release is merged.

The provenance and redistribution terms of `Chamfer3D/` must likewise be
confirmed before the public release is merged.
