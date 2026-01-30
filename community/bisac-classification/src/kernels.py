"""
Story Operators Kernel Library
==============================

Comprehensive kernel implementations for RKHS-based narrative analysis.
Supports the three primary use cases from Story Operators:

1. Book-to-book similarity (Cosine Kernel)
   - Measures semantic angle, ignores magnitude
   - Ideal for comparing whole works regardless of length

2. Character state similarity (RBF/Gaussian Kernel)
   - Tunable bandwidth via gamma parameter
   - Small gamma = strict matching, large gamma = broad grouping

3. Plot structure similarity (Global Alignment Kernel)
   - Handles sequence stretching/compression
   - Based on Cuturi (2011) soft-DTW formulation

Additional kernels:
- Linear: Simple dot product
- Polynomial: Captures higher-order feature interactions
- Composite: Weighted combination of multiple kernels

Reference:
- Cuturi, M. (2011). Fast Global Alignment Kernels. ICML.
- Schölkopf, B. & Smola, A. (2002). Learning with Kernels.
"""

import numpy as np
from typing import Dict, Any, Optional, List, Union, Callable
from dataclasses import dataclass
from enum import Enum
import warnings


class KernelType(Enum):
    """Supported kernel types for RKHS analysis."""
    COSINE = "cosine"
    RBF = "rbf"
    LINEAR = "linear"
    POLYNOMIAL = "polynomial"
    GAK = "gak"  # Global Alignment Kernel
    COMPOSITE = "composite"


@dataclass
class KernelConfig:
    """Configuration for kernel computation."""
    kernel_type: KernelType
    params: Dict[str, Any]

    @classmethod
    def cosine(cls) -> 'KernelConfig':
        """Default cosine kernel for book-to-book similarity."""
        return cls(KernelType.COSINE, {})

    @classmethod
    def rbf(cls, gamma: float = 1.0) -> 'KernelConfig':
        """
        RBF kernel for character state similarity.

        Args:
            gamma: Bandwidth parameter.
                   Small gamma (0.1) = strict matching
                   Large gamma (10.0) = broad grouping
        """
        return cls(KernelType.RBF, {"gamma": gamma})

    @classmethod
    def polynomial(cls, degree: int = 2, coef0: float = 1.0) -> 'KernelConfig':
        """
        Polynomial kernel for hierarchical structure analysis.

        Args:
            degree: Polynomial degree (2 = quadratic, 3 = cubic)
            coef0: Constant term (affects sparsity of similarity)
        """
        return cls(KernelType.POLYNOMIAL, {"degree": degree, "coef0": coef0})

    @classmethod
    def gak(cls, sigma: float = 1.0, triangular: int = 0) -> 'KernelConfig':
        """
        Global Alignment Kernel for plot structure similarity.

        Args:
            sigma: Bandwidth for local similarity
            triangular: Sakoe-Chiba band constraint (0 = no constraint)
        """
        return cls(KernelType.GAK, {"sigma": sigma, "triangular": triangular})


# =============================================================================
# POINT KERNELS (for comparing single embeddings)
# =============================================================================

def cosine_kernel(x: np.ndarray, y: np.ndarray, **kwargs) -> float:
    """
    Cosine kernel: measures angle between vectors, ignoring magnitude.

    Ideal for book-to-book comparison where we care about WHAT a text
    is about, not how long it is.

    K(x, y) = <x, y> / (||x|| * ||y||)

    Args:
        x: First feature vector
        y: Second feature vector

    Returns:
        Similarity in range [-1, 1], typically [0, 1] for embeddings
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)

    if norm_x == 0 or norm_y == 0:
        return 0.0

    return float(np.dot(x, y) / (norm_x * norm_y))


def rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float = 1.0, **kwargs) -> float:
    """
    Radial Basis Function (Gaussian) kernel with tunable bandwidth.

    Ideal for character state comparison where we want to control
    how strictly states must match to be considered similar.

    K(x, y) = exp(-gamma * ||x - y||^2)

    Args:
        x: First feature vector
        y: Second feature vector
        gamma: Bandwidth parameter
               - Small gamma (0.01-0.1): Only very similar states match
               - Medium gamma (0.5-2.0): Moderate clustering
               - Large gamma (5.0-10.0): Broad grouping

    Returns:
        Similarity in range (0, 1], where 1 = identical
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    diff = x - y
    sq_dist = np.dot(diff, diff)

    return float(np.exp(-gamma * sq_dist))


def linear_kernel(x: np.ndarray, y: np.ndarray, **kwargs) -> float:
    """
    Linear kernel: simple dot product.

    K(x, y) = <x, y>

    Args:
        x: First feature vector
        y: Second feature vector

    Returns:
        Dot product (unbounded, can be negative)
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    return float(np.dot(x, y))


def polynomial_kernel(x: np.ndarray, y: np.ndarray,
                      degree: int = 2, coef0: float = 1.0, **kwargs) -> float:
    """
    Polynomial kernel: captures higher-order feature interactions.

    Useful for hierarchical narrative structures where combinations
    of features matter more than individual features.

    K(x, y) = (<x, y> + coef0)^degree

    Args:
        x: First feature vector
        y: Second feature vector
        degree: Polynomial degree (2 = quadratic interactions)
        coef0: Constant term (1.0 is standard)

    Returns:
        Polynomial similarity (can be large for high degrees)
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    return float((np.dot(x, y) + coef0) ** degree)


# =============================================================================
# SEQUENCE KERNELS (for comparing narrative trajectories)
# =============================================================================

def _soft_min(values: np.ndarray, gamma: float) -> float:
    """Soft minimum using log-sum-exp trick for numerical stability."""
    min_val = np.min(values)
    return min_val - gamma * np.log(np.sum(np.exp(-(values - min_val) / gamma)))


def global_alignment_kernel(seq_a: np.ndarray, seq_b: np.ndarray,
                            sigma: float = 1.0,
                            triangular: int = 0,
                            **kwargs) -> float:
    """
    Global Alignment Kernel (GAK) for comparing narrative sequences.

    Based on Cuturi (2011), this kernel measures structural similarity
    between sequences while allowing for stretching and compression.
    A story told over 1,200 pages vs 200 pages can still have high
    similarity if the structure is preserved.

    This implements the log-space version for numerical stability.

    Args:
        seq_a: First sequence as (n, d) array where n = length, d = embedding dim
        seq_b: Second sequence as (m, d) array
        sigma: Bandwidth parameter for local similarities
               - Small sigma: Strict local matching required
               - Large sigma: More tolerance for local differences
        triangular: Sakoe-Chiba band width (0 = no constraint)
                    Limits how much sequences can stretch/compress

    Returns:
        Kernel similarity (positive, can be > 1)

    References:
        Cuturi, M. (2011). Fast Global Alignment Kernels. ICML.
        Cuturi, M. & Blondel, M. (2017). Soft-DTW. ICML.
    """
    seq_a = np.asarray(seq_a, dtype=np.float64)
    seq_b = np.asarray(seq_b, dtype=np.float64)

    # Handle 1D sequences (single feature per timestep)
    if seq_a.ndim == 1:
        seq_a = seq_a.reshape(-1, 1)
    if seq_b.ndim == 1:
        seq_b = seq_b.reshape(-1, 1)

    n, d1 = seq_a.shape
    m, d2 = seq_b.shape

    if d1 != d2:
        raise ValueError(f"Sequence dimensions must match: {d1} vs {d2}")

    # Compute pairwise squared distances
    # D[i,j] = ||seq_a[i] - seq_b[j]||^2
    D = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            diff = seq_a[i] - seq_b[j]
            D[i, j] = np.dot(diff, diff)

    # Log of local kernel values (work in log-space for stability)
    # log_K[i,j] = -D[i,j] / (2 * sigma^2)
    log_K = -D / (2 * sigma * sigma)

    # Dynamic programming in log-space
    # log_R[i,j] = log of sum of all alignment paths from (0,0) to (i,j)
    NEG_INF = -1e100
    log_R = np.full((n + 1, m + 1), NEG_INF)
    log_R[0, 0] = 0.0  # log(1) = 0

    def log_sum_exp(a, b, c):
        """Numerically stable log(exp(a) + exp(b) + exp(c))"""
        max_val = max(a, b, c)
        if max_val == NEG_INF:
            return NEG_INF
        return max_val + np.log(np.exp(a - max_val) + np.exp(b - max_val) + np.exp(c - max_val))

    # Fill DP table
    for i in range(1, n + 1):
        j_start = 1
        j_end = m + 1

        # Apply Sakoe-Chiba band if specified
        if triangular > 0:
            j_start = max(1, i - triangular)
            j_end = min(m + 1, i + triangular + 1)

        for j in range(j_start, j_end):
            # Three possible transitions (in log-space):
            # log(K_local * (R[i-1,j-1] + R[i-1,j] + R[i,j-1]))
            # = log_K + log(R[i-1,j-1] + R[i-1,j] + R[i,j-1])
            # = log_K + log_sum_exp(log_R[i-1,j-1], log_R[i-1,j], log_R[i,j-1])
            log_R[i, j] = log_K[i-1, j-1] + log_sum_exp(
                log_R[i-1, j-1], log_R[i-1, j], log_R[i, j-1]
            )

    result = log_R[n, m]
    if result == NEG_INF:
        return 0.0
    return float(np.exp(result))


def normalized_gak(seq_a: np.ndarray, seq_b: np.ndarray,
                   sigma: float = 1.0, triangular: int = 0,
                   **kwargs) -> float:
    """
    Normalized Global Alignment Kernel.

    Normalizes GAK to range [0, 1] using:
    K_norm(a, b) = K(a, b) / sqrt(K(a, a) * K(b, b))

    This makes the kernel comparable across sequence pairs of
    different lengths and complexities.

    Args:
        seq_a: First sequence
        seq_b: Second sequence
        sigma: Bandwidth parameter
        triangular: Sakoe-Chiba band width

    Returns:
        Normalized similarity in range [0, 1]
    """
    k_ab = global_alignment_kernel(seq_a, seq_b, sigma, triangular)
    k_aa = global_alignment_kernel(seq_a, seq_a, sigma, triangular)
    k_bb = global_alignment_kernel(seq_b, seq_b, sigma, triangular)

    denom = np.sqrt(k_aa * k_bb)
    if denom == 0:
        return 0.0

    return float(k_ab / denom)


# =============================================================================
# COMPOSITE KERNELS
# =============================================================================

def composite_kernel(x: np.ndarray, y: np.ndarray,
                     kernels: List[Dict[str, Any]],
                     weights: Optional[List[float]] = None,
                     **kwargs) -> float:
    """
    Composite kernel: weighted combination of multiple kernels.

    Useful when similarity should consider multiple aspects:
    e.g., 70% semantic (cosine) + 30% structural (polynomial)

    Args:
        x: First feature vector
        y: Second feature vector
        kernels: List of kernel configs, each with 'type' and 'params'
        weights: Optional weights (default: equal weighting)

    Returns:
        Weighted sum of kernel values

    Example:
        kernels = [
            {"type": "cosine", "params": {}},
            {"type": "rbf", "params": {"gamma": 0.5}}
        ]
        weights = [0.7, 0.3]
    """
    if weights is None:
        weights = [1.0 / len(kernels)] * len(kernels)

    if len(kernels) != len(weights):
        raise ValueError("Number of kernels must match number of weights")

    total = 0.0
    for kernel_config, weight in zip(kernels, weights):
        k_type = kernel_config.get("type", "cosine")
        k_params = kernel_config.get("params", {})

        k_func = KERNEL_REGISTRY.get(k_type)
        if k_func is None:
            raise ValueError(f"Unknown kernel type: {k_type}")

        total += weight * k_func(x, y, **k_params)

    return float(total)


# =============================================================================
# KERNEL REGISTRY AND DISPATCHER
# =============================================================================

KERNEL_REGISTRY: Dict[str, Callable] = {
    "cosine": cosine_kernel,
    "rbf": rbf_kernel,
    "gaussian": rbf_kernel,  # Alias
    "linear": linear_kernel,
    "polynomial": polynomial_kernel,
    "poly": polynomial_kernel,  # Alias
    "gak": global_alignment_kernel,
    "global_alignment": global_alignment_kernel,  # Alias
    "normalized_gak": normalized_gak,
    "composite": composite_kernel,
}


def compute_kernel(x: np.ndarray, y: np.ndarray,
                   kernel_type: str = "cosine",
                   kernel_params: Optional[Dict[str, Any]] = None) -> float:
    """
    Unified kernel computation dispatcher.

    This is the main entry point for kernel computations in Story Operators.

    Args:
        x: First feature vector or sequence
        y: Second feature vector or sequence
        kernel_type: One of: cosine, rbf, linear, polynomial, gak, composite
        kernel_params: Kernel-specific parameters

    Returns:
        Kernel similarity value

    Examples:
        # Book-to-book (cosine)
        sim = compute_kernel(book1_embedding, book2_embedding, "cosine")

        # Character states (RBF with tuned gamma)
        sim = compute_kernel(state1, state2, "rbf", {"gamma": 0.5})

        # Plot structure (GAK)
        sim = compute_kernel(plot1_sequence, plot2_sequence, "gak", {"sigma": 2.0})
    """
    if kernel_params is None:
        kernel_params = {}

    kernel_func = KERNEL_REGISTRY.get(kernel_type.lower())

    if kernel_func is None:
        available = list(KERNEL_REGISTRY.keys())
        raise ValueError(f"Unknown kernel type '{kernel_type}'. Available: {available}")

    return kernel_func(x, y, **kernel_params)


def compute_gram_matrix(vectors: List[np.ndarray],
                        kernel_type: str = "cosine",
                        kernel_params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """
    Compute the Gram (kernel) matrix for a collection of vectors.

    The Gram matrix K[i,j] = k(vectors[i], vectors[j]) captures all
    pairwise similarities and is fundamental to RKHS analysis.

    Args:
        vectors: List of feature vectors
        kernel_type: Kernel to use
        kernel_params: Kernel parameters

    Returns:
        n x n symmetric positive semi-definite matrix
    """
    n = len(vectors)
    K = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            sim = compute_kernel(vectors[i], vectors[j], kernel_type, kernel_params)
            K[i, j] = sim
            K[j, i] = sim  # Symmetric

    return K


def select_gamma(vectors: List[np.ndarray], percentile: float = 50.0) -> float:
    """
    Automatically select gamma for RBF kernel using median heuristic.

    The median heuristic sets gamma = 1 / (2 * median_distance^2),
    which tends to produce good results across many datasets.

    Args:
        vectors: Collection of feature vectors
        percentile: Percentile of distances to use (50 = median)

    Returns:
        Recommended gamma value
    """
    vectors = [np.asarray(v, dtype=np.float64) for v in vectors]

    # Compute pairwise distances
    distances = []
    n = len(vectors)
    for i in range(n):
        for j in range(i + 1, n):
            diff = vectors[i] - vectors[j]
            distances.append(np.sqrt(np.dot(diff, diff)))

    if not distances:
        return 1.0

    median_dist = np.percentile(distances, percentile)
    if median_dist == 0:
        return 1.0

    return 1.0 / (2 * median_dist * median_dist)


# =============================================================================
# KERNEL VALIDATION
# =============================================================================

def verify_psd(K: np.ndarray, tol: float = 1e-8) -> bool:
    """
    Verify that a kernel matrix is positive semi-definite.

    A valid kernel must produce PSD Gram matrices. This function
    checks by computing eigenvalues.

    Args:
        K: Gram matrix to verify
        tol: Tolerance for negative eigenvalues

    Returns:
        True if PSD, False otherwise
    """
    eigenvalues = np.linalg.eigvalsh(K)
    return bool(np.all(eigenvalues >= -tol))


def kernel_summary(kernel_type: str) -> str:
    """Get a human-readable summary of a kernel type."""
    summaries = {
        "cosine": "Cosine kernel: measures semantic angle, ignores magnitude. "
                  "Best for comparing whole works regardless of length.",
        "rbf": "RBF (Gaussian) kernel: tunable bandwidth via gamma. "
               "Small gamma = strict matching, large gamma = broad grouping.",
        "linear": "Linear kernel: simple dot product. "
                  "Reflects both direction and magnitude.",
        "polynomial": "Polynomial kernel: captures higher-order feature interactions. "
                      "Useful for hierarchical structures.",
        "gak": "Global Alignment Kernel: compares sequence structure. "
               "Handles stretching/compression for plot comparison.",
        "normalized_gak": "Normalized GAK: GAK scaled to [0,1] range.",
        "composite": "Composite kernel: weighted combination of multiple kernels.",
    }
    return summaries.get(kernel_type.lower(), f"Unknown kernel type: {kernel_type}")
