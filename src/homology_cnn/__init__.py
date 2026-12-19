"""HomologyCNN: Homology-assisted Convolutional Neural Networks for 2D/3D classification."""

from __future__ import annotations

from .datasets import (
    MORPHOLOGY_2D_CLASSES,
    TOPOLOGY_3D_CLASSES,
    apply_2d_geometric_perturbation,
    generate_2d_morphology_dataset,
    generate_3d_topological_volumes,
    load_mnist_2d,
    load_mnist_3d,
    sample_fewshot_subset,
)
from .features import (
    FeatureMode,
    HomologyFeatureConfig,
    channel_names,
    compute_homology_channels,
    compute_persistence_summary_vector,
    max_gaussian_envelope,
    num_output_channels,
    stack_dataset_features,
    stack_persistence_vectors,
)
from .filtrations import (
    foreground_signed_distance,
    normalize_unit,
    otsu_threshold,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "FeatureMode",
    "HomologyFeatureConfig",
    "MORPHOLOGY_2D_CLASSES",
    "TOPOLOGY_3D_CLASSES",
    "apply_2d_geometric_perturbation",
    "channel_names",
    "compute_homology_channels",
    "compute_persistence_summary_vector",
    "foreground_signed_distance",
    "generate_2d_morphology_dataset",
    "generate_3d_topological_volumes",
    "load_mnist_2d",
    "load_mnist_3d",
    "max_gaussian_envelope",
    "normalize_unit",
    "num_output_channels",
    "otsu_threshold",
    "sample_fewshot_subset",
    "stack_dataset_features",
    "stack_persistence_vectors",
]
