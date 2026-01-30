"""
PG-19 Enhancements

Enhanced tooling for the DeepMind PG-19 dataset:
- BISAC Classification (dual-method: keyword + RKHS)
- Gutenberg ID Mapping
- RKHS Kernel Library
- Genre-specific Analyzers
"""

from .pg19_bisac_classifier import PG19BISACClassifier
from .kernels import (
    cosine_kernel,
    rbf_kernel,
    compute_gram_matrix,
    compute_kernel
)
from .naval_republication_analyzer import (
    NavalRepublicationAnalyzer,
    QualityThresholds,
    NavalTitle
)

__version__ = "1.0.0"
__all__ = [
    "PG19BISACClassifier",
    "cosine_kernel",
    "rbf_kernel",
    "compute_gram_matrix",
    "compute_kernel",
    "NavalRepublicationAnalyzer",
    "QualityThresholds",
    "NavalTitle",
]
