#!/usr/bin/env python3
"""
Naval History Republication Analyzer
=====================================

Analyzes PG-19 Naval History titles for republication potential using
RKHS (Reproducing Kernel Hilbert Space) semantic mapping and Story Operators
transform recommendations.

For the Warships & Navies imprint, this module:
1. Extracts high-confidence naval titles from dual-method BISAC classification
2. Builds an 8-dimensional naval-specific feature space
3. Creates RKHS semantic maps for clustering and white space analysis
4. Computes republication scores based on modern interest alignment
5. Recommends appropriate Story Operators transforms for each candidate

Usage:
    python naval_republication_analyzer.py --analyze
    python naval_republication_analyzer.py --top-100
    python naval_republication_analyzer.py --visualize

Author: Warships & Navies Imprint / Codexes Factory
"""

import json
import logging
import re
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional, Any, Set
from collections import defaultdict, Counter
from datetime import datetime
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import RKHS kernel library
try:
    from codexes.modules.rkhs.kernels import (
        cosine_kernel, rbf_kernel, compute_kernel, compute_gram_matrix
    )
    RKHS_AVAILABLE = True
except ImportError:
    try:
        from .kernels import cosine_kernel, rbf_kernel, compute_kernel, compute_gram_matrix
        RKHS_AVAILABLE = True
    except ImportError:
        RKHS_AVAILABLE = False
        logger.warning("RKHS kernels not available")

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "pg19_universe"
OUTPUT_DIR = Path(__file__).parents[4] / "output" / "reports" / "naval_republication"


# =============================================================================
# NAVAL-SPECIFIC FEATURE DEFINITIONS
# =============================================================================

# Naval era classification (normalized 0-1)
NAVAL_ERAS = {
    "age_of_sail": (1500, 1850, 0.0, 0.25),      # Sailing warships
    "transition": (1850, 1880, 0.25, 0.4),        # Steam/sail hybrid
    "ironclad": (1860, 1890, 0.4, 0.55),          # Ironclad era
    "pre_dreadnought": (1890, 1906, 0.55, 0.7),   # Pre-dreadnought
    "dreadnought": (1906, 1920, 0.7, 0.85),       # Dreadnought era
    "interwar": (1920, 1939, 0.85, 0.95),         # Treaty era
    "wwii_plus": (1939, 2000, 0.95, 1.0),         # WWII and later
}

# Content type indicators
CONTENT_TYPES = {
    "memoir": ["memoir", "reminiscences", "recollections", "my life", "autobiography"],
    "history": ["history", "histories", "historical", "chronicle", "annals", "naval operations"],
    "technical": ["manual", "handbook", "guide", "treatise", "navigation", "seamanship", "gunnery"],
    "fiction": ["novel", "romance", "tale", "story", "adventure"],
    "biography": ["life of", "biography", "admiral", "captain", "memoirs of", "commodore"],
    "voyage": ["voyage", "cruise", "expedition", "journals", "travels"],
    "operations": ["operations", "campaign", "battle", "war of", "blockade"],
}

# Juvenile fiction and pulp series indicators (exclude from W&N imprint)
JUVENILE_INDICATORS = [
    "boy scouts", "boys'", "boys of", "boy volunteers", "boys with",
    "brighton boys", "battleship boys", "submarine boys", "motor boat boys",
    "navy boys", "radio boys", "two boys", "three boys", "young",
    "for boys", "boy's", "rover boys", "dreadnought boys",
    # Pulp fiction series
    "tom swift", "frank reade", "rival submarines", "dick prescott",
    "dave darrin", "don sturdy", "motor boys", "outdoor girls",
    # Other juvenile series
    "chums", "darewell"
]

# False positive exclusions (matches "ship" in "worship" etc.)
FALSE_POSITIVE_EXCLUSIONS = [
    "worship", "worshipper", "fellowship", "friendship", "hardship", "relationship",
    "scholarship", "sponsorship", "leadership", "membership", "ownership",
    "cicero", "treatise on friendship", "incubus", "night-mare",
    "russian novelists", "henry esmond", "pendennis", "wilhelm meister"
]

# =============================================================================
# NAVAL-ADJACENT BISAC CATEGORIES
# =============================================================================
# These categories contain naval/maritime content beyond the core "Naval" category
# Total ~650 books across these categories in PG-19

NAVAL_ADJACENT_CATEGORIES = {
    # Core naval categories (always include)
    "core": [
        "HISTORY / Military / Naval",           # 298 books
        "FICTION / Sea Stories",                # 168 books
        "TRANSPORTATION / Ships & Shipbuilding", # 45 books
        "HISTORY / Maritime History & Piracy",  # 37 books
    ],
    # Adjacent categories (include with keyword filtering)
    "adjacent": [
        "BIOGRAPHY & AUTOBIOGRAPHY / Military",  # 101 books (filter for naval figures)
        "HISTORY / Military / Strategy",         # 59 books (filter for naval strategy)
        "HISTORY / Military / Aviation",         # 49 books (filter for naval aviation)
        "FICTION / War & Military",              # 159 books (filter for naval war)
        "FICTION / Action & Adventure",          # 1015 books (filter for sea adventures)
        "TRAVEL / Polar Regions",                # 20 books (filter for naval exploration)
        "HISTORY / Wars & Conflicts",            # 2321 books (filter for naval conflicts)
    ],
    # Broad categories requiring strict keyword filtering
    "broad": [
        "BIOGRAPHY & AUTOBIOGRAPHY / Adventurers & Explorers",  # 12 books
        "HISTORY / Europe / Great Britain",      # 570 books (filter for Royal Navy)
        "HISTORY / United States",               # 797 books (filter for USN)
    ]
}

# Keywords required for adjacent/broad categories
ADJACENT_CATEGORY_KEYWORDS = {
    "BIOGRAPHY & AUTOBIOGRAPHY / Military": ["admiral", "commodore", "captain", "navy", "naval", "fleet"],
    "HISTORY / Military / Strategy": ["naval", "sea power", "maritime", "fleet"],
    "HISTORY / Military / Aviation": ["naval aviation", "seaplane", "carrier", "flying boat"],
    "FICTION / War & Military": ["naval", "navy", "ship", "submarine", "sea", "fleet"],
    "FICTION / Action & Adventure": ["ship", "sea", "voyage", "sailor", "captain", "pirate", "naval"],
    "TRAVEL / Polar Regions": ["ship", "expedition", "voyage", "naval"],
    "HISTORY / Wars & Conflicts": ["naval", "navy", "fleet", "ship", "blockade", "sea"],
    "BIOGRAPHY & AUTOBIOGRAPHY / Adventurers & Explorers": ["voyage", "ship", "sea", "naval", "captain"],
    "HISTORY / Europe / Great Britain": ["royal navy", "admiralty", "fleet", "naval"],
    "HISTORY / United States": ["navy", "naval", "fleet", "ship", "blockade"],
}


# =============================================================================
# QUALITY THRESHOLDS (Configurable via sliders)
# =============================================================================

@dataclass
class QualityThresholds:
    """
    Configurable quality thresholds for republication candidate filtering.

    These thresholds can be adjusted via UI sliders to control the
    stringency of candidate selection. Defaults are calibrated to
    include the original 100 high-quality candidates.
    """
    # Minimum republication score (0.0-1.0)
    # Default 0.45 includes ~100 candidates from naval-only analysis
    min_republication_score: float = 0.45

    # Minimum BISAC classification confidence (0.0-1.0)
    # Default 0.3 is permissive to include more titles
    min_confidence: float = 0.3

    # Minimum modern interest alignment (0.0-1.0)
    # Default 0.0 allows all titles through
    min_modern_interest: float = 0.0

    # Minimum keyword richness (0.0-1.0)
    # Default 0.0 allows all titles through
    min_keyword_richness: float = 0.0

    # Exclude juvenile fiction entirely
    exclude_juvenile: bool = True

    # Exclude false positives (worship, fellowship, etc.)
    exclude_false_positives: bool = True

    # Minimum naval keyword matches for adjacent categories
    # Default 1 catches naval biographies like "Admiral Farragut"
    min_adjacent_keywords: int = 1

    # Include adjacent categories (expands from ~300 to ~650 titles)
    include_adjacent_categories: bool = True

    # Include broad categories (requires strict keyword filtering)
    include_broad_categories: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "min_republication_score": self.min_republication_score,
            "min_confidence": self.min_confidence,
            "min_modern_interest": self.min_modern_interest,
            "min_keyword_richness": self.min_keyword_richness,
            "exclude_juvenile": self.exclude_juvenile,
            "exclude_false_positives": self.exclude_false_positives,
            "min_adjacent_keywords": self.min_adjacent_keywords,
            "include_adjacent_categories": self.include_adjacent_categories,
            "include_broad_categories": self.include_broad_categories,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'QualityThresholds':
        """Create from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def permissive(cls) -> 'QualityThresholds':
        """Factory for permissive thresholds (maximum candidates)."""
        return cls(
            min_republication_score=0.0,
            min_confidence=0.2,
            min_modern_interest=0.0,
            min_keyword_richness=0.0,
            exclude_juvenile=True,
            exclude_false_positives=True,
            min_adjacent_keywords=1,
            include_adjacent_categories=True,
            include_broad_categories=True,
        )

    @classmethod
    def strict(cls) -> 'QualityThresholds':
        """Factory for strict thresholds (highest quality only)."""
        return cls(
            min_republication_score=0.65,
            min_confidence=0.5,
            min_modern_interest=0.5,
            min_keyword_richness=0.3,
            exclude_juvenile=True,
            exclude_false_positives=True,
            min_adjacent_keywords=3,
            include_adjacent_categories=True,
            include_broad_categories=False,
        )

    @classmethod
    def default_100(cls) -> 'QualityThresholds':
        """Factory for thresholds that yield approximately 100 candidates from core naval only."""
        return cls(
            min_republication_score=0.45,
            min_confidence=0.3,
            min_modern_interest=0.0,
            min_keyword_richness=0.0,
            exclude_juvenile=True,
            exclude_false_positives=True,
            min_adjacent_keywords=1,  # Lowered to catch single-keyword titles
            include_adjacent_categories=False,  # Original 100 used naval-only
            include_broad_categories=False,
        )

# Geographic focus keywords
GEOGRAPHIC_FOCUS = {
    "atlantic": ["atlantic", "north sea", "baltic", "mediterranean", "channel", "caribbean", "west indies"],
    "pacific": ["pacific", "asia", "china", "japan", "philippines", "australia"],
    "arctic": ["arctic", "polar", "north pole", "northwest passage", "ice"],
    "global": ["world", "circumnavigation", "round the world"],
}

# Technology focus keywords
TECH_FOCUS = {
    "sail": ["sail", "rigging", "mast", "canvas", "frigate", "ship of the line", "brig", "sloop"],
    "steam": ["steam", "coal", "paddle", "screw", "propeller", "engine"],
    "submarine": ["submarine", "u-boat", "torpedo", "underwater", "submersible"],
    "aviation": ["seaplane", "carrier", "aircraft", "naval aviation", "flying boat"],
    "ironclad": ["ironclad", "armor", "turret", "monitor"],
}

# High-interest naval keywords (for scoring)
HIGH_VALUE_KEYWORDS = [
    # Famous conflicts
    "trafalgar", "jutland", "tsushima", "santiago", "manila bay", "midway",
    "pearl harbor", "coral sea", "guadalcanal", "leyte", "1812",
    # Famous ships
    "victory", "constitution", "monitor", "merrimac", "bismarck", "yamato",
    "tirpitz", "hood", "dreadnought", "maine", "lusitania",
    # Famous figures
    "nelson", "drake", "cochrane", "farragut", "mahan", "nimitz", "halsey",
    "fisher", "jellicoe", "beatty", "dewey", "jones", "decatur",
    # Vessel types of interest
    "battleship", "destroyer", "cruiser", "submarine", "carrier", "frigate",
    "corvette", "torpedo boat", "patrol", "gunboat", "ironclad", "monitor",
    # Operations
    "blockade", "convoy", "amphibious", "landing", "bombardment",
]

# Story Operators Transform Types
TRANSFORM_TYPES = {
    "annotated_edition": {
        "name": "Annotated Edition",
        "description": "Add modern context, maps, indices, scholarly apparatus",
        "best_for": ["technical", "history", "operations"],
        "output": "scholarly_edition"
    },
    "temporal_shift": {
        "name": "Temporal Shift",
        "description": "Update language and context for modern readers",
        "best_for": ["memoir", "biography", "voyage"],
        "output": "accessible_history"
    },
    "arc_expansion": {
        "name": "Arc Expansion",
        "description": "Expand single incident into full narrative",
        "best_for": ["operations", "voyage"],
        "output": "extended_edition"
    },
    "novelization": {
        "name": "Novelization",
        "description": "Transform documentary into narrative nonfiction",
        "best_for": ["memoir", "voyage", "biography"],
        "output": "creative_nonfiction"
    },
    "synthesis": {
        "name": "Synthesis/Blending",
        "description": "Combine multiple related sources into comprehensive volume",
        "best_for": ["history", "technical"],
        "output": "comprehensive_volume"
    },
    "perspective_transform": {
        "name": "Perspective Transform",
        "description": "Reframe period voice for modern historian perspective",
        "best_for": ["memoir", "history"],
        "output": "contemporary_rewrite"
    }
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class NavalTitle:
    """Represents a PG-19 naval history title with analysis metadata."""
    book_id: str
    title: str
    publication_year: Optional[int]
    bisac_code: str
    bisac_path: str
    confidence: float
    matched_keywords: List[str] = field(default_factory=list)

    # 8-dimensional feature vector
    features: Optional[np.ndarray] = None

    # Analysis results
    naval_era: str = "unknown"
    content_type: str = "unknown"
    geographic_focus: str = "global"
    technology_focus: str = "mixed"
    conflict_intensity: float = 0.0
    keyword_richness: float = 0.0

    # Scoring
    republication_score: float = 0.0
    modern_interest_alignment: float = 0.0
    white_space_value: float = 0.0
    transform_feasibility: float = 0.0

    # Transform recommendations
    primary_transform: str = ""
    secondary_transform: str = ""
    proposed_title: str = ""

    # Clustering
    cluster_id: int = -1
    cluster_name: str = ""


@dataclass
class NavalCluster:
    """Represents a thematic cluster of naval titles."""
    cluster_id: int
    name: str
    description: str
    centroid: np.ndarray
    member_ids: List[str]
    coverage_density: float = 0.0
    dominant_era: str = ""
    dominant_type: str = ""


# =============================================================================
# NAVAL REPUBLICATION ANALYZER
# =============================================================================

class NavalRepublicationAnalyzer:
    """
    Analyzes PG-19 Naval History titles for republication potential.

    Uses RKHS semantic mapping with naval-specific kernel features
    to identify high-value republication candidates for the Warships & Navies imprint.

    Now supports naval-adjacent categories and configurable quality thresholds.
    """

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        output_dir: Path = OUTPUT_DIR,
        thresholds: Optional[QualityThresholds] = None
    ):
        """
        Initialize analyzer with data paths and quality thresholds.

        Args:
            data_dir: Path to PG-19 data directory
            output_dir: Path for output reports
            thresholds: Quality thresholds for filtering (uses defaults if None)
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Quality thresholds (configurable via sliders)
        self.thresholds = thresholds or QualityThresholds()

        self.titles: Dict[str, NavalTitle] = {}
        self.clusters: List[NavalCluster] = []
        self.gram_matrix: Optional[np.ndarray] = None

        # Track category sources for analysis
        self.category_sources: Dict[str, str] = {}  # book_id -> category_type

        # Modern interest weights (from research)
        self.modern_interests = self._load_modern_interests()

    def _load_modern_interests(self) -> Dict[str, float]:
        """
        Define modern naval history interest areas with relative weights.

        These are based on current publishing trends, Amazon bestseller analysis,
        and Naval Institute Press topics.
        """
        return {
            # High interest areas (weight 1.0)
            "submarine_warfare": 1.0,
            "pearl_harbor": 1.0,
            "wwi_naval": 0.9,
            "battle_of_jutland": 0.9,
            "dreadnought_era": 0.85,
            "us_civil_war_naval": 0.85,
            "age_of_sail_tactics": 0.8,
            "nelson_era": 0.8,

            # Medium-high interest (weight 0.7-0.8)
            "war_of_1812": 0.75,
            "privateers_commerce_raiding": 0.75,
            "ironclad_warfare": 0.7,
            "spanish_american_war": 0.7,
            "arctic_exploration": 0.7,
            "naval_aviation_origins": 0.7,

            # Medium interest (weight 0.5-0.7)
            "great_lakes_naval": 0.65,
            "small_craft_coastal": 0.65,
            "napoleonic_naval": 0.6,
            "blockade_operations": 0.6,
            "amphibious_warfare": 0.6,
            "pacific_station": 0.55,

            # Niche interest (weight 0.3-0.5)
            "river_warfare": 0.5,
            "torpedo_boats": 0.5,
            "coastal_defense": 0.45,
            "naval_logistics": 0.4,
            "fire_control": 0.4,
        }

    def load_naval_titles(self, min_confidence: Optional[float] = None) -> int:
        """
        Load and filter naval titles from BISAC classification.

        Includes core naval categories plus optional naval-adjacent categories
        based on threshold settings.

        Args:
            min_confidence: Minimum BISAC confidence threshold (uses self.thresholds if None)

        Returns:
            Number of titles loaded
        """
        if min_confidence is None:
            min_confidence = self.thresholds.min_confidence

        bisac_file = self.data_dir / "pg19_bisac_classification_dual.json"

        if not bisac_file.exists():
            logger.error(f"BISAC classification not found: {bisac_file}")
            return 0

        with open(bisac_file) as f:
            data = json.load(f)

        logger.info(f"Loading naval titles from {len(data['classifications'])} total books...")
        logger.info(f"Thresholds: confidence>={min_confidence}, "
                   f"adjacent_categories={self.thresholds.include_adjacent_categories}, "
                   f"broad_categories={self.thresholds.include_broad_categories}")

        # Naval-specific keywords for filtering
        naval_keywords = {
            'navy', 'naval', 'ship', 'ships', 'fleet', 'fleets', 'admiral', 'admirals',
            'battleship', 'warship', 'submarine', 'submarines', 'torpedo', 'cruiser',
            'destroyer', 'frigate', 'corvette', 'ironclad', 'dreadnought', 'sailor',
            'mariner', 'maritime', 'seafaring', 'seaman', 'nautical', 'midshipman',
            'commodore', 'squadron', 'blockade', 'privateer', 'pirate', 'corsair',
            'voyage', 'captain', 'anchor', 'mast', 'sail', 'deck', 'hull', 'stern',
            'bow', 'keel', 'port', 'harbor', 'harbour', 'ocean', 'sea'
        }

        # Build list of active BISAC paths to match
        active_core_paths = NAVAL_ADJACENT_CATEGORIES["core"]
        active_adjacent_paths = NAVAL_ADJACENT_CATEGORIES["adjacent"] if self.thresholds.include_adjacent_categories else []
        active_broad_paths = NAVAL_ADJACENT_CATEGORIES["broad"] if self.thresholds.include_broad_categories else []

        # Track stats
        stats = {"core": 0, "adjacent": 0, "broad": 0, "keyword_only": 0, "rejected": 0}

        for c in data['classifications']:
            title = c.get('title', '')
            title_lower = title.lower()
            primary_path = c.get('primary_path', '') or ''
            secondary_path = c.get('secondary_path', '') or ''
            confidence = c.get('confidence', 0)
            keywords = c.get('matched_keywords', [])
            book_id = c.get('book_id', '')

            if confidence < min_confidence:
                stats["rejected"] += 1
                continue

            # Determine category type and whether to include
            category_type = None
            include = False

            # Check core categories (always include)
            for core_path in active_core_paths:
                # Use exact match OR check if primary/secondary starts with core_path
                path_match = (
                    primary_path == core_path or
                    secondary_path == core_path or
                    primary_path.startswith(core_path + " /") or
                    secondary_path.startswith(core_path + " /")
                )
                if path_match:
                    category_type = "core"
                    include = True
                    break

            # Check adjacent categories (require keyword matches)
            if not include and active_adjacent_paths:
                for adj_path in active_adjacent_paths:
                    # Use exact match OR check if primary/secondary starts with adj_path
                    # to handle both exact matches and subcategory relationships
                    path_match = (
                        primary_path == adj_path or
                        secondary_path == adj_path or
                        primary_path.startswith(adj_path + " /") or
                        secondary_path.startswith(adj_path + " /")
                    )
                    if path_match:
                        # Check for required keywords
                        required_keywords = ADJACENT_CATEGORY_KEYWORDS.get(adj_path, [])
                        keyword_matches = sum(1 for kw in required_keywords if kw in title_lower)
                        if keyword_matches >= self.thresholds.min_adjacent_keywords:
                            category_type = "adjacent"
                            include = True
                            logger.debug(f"Adjacent match: {title[:50]} -> {adj_path} (keywords: {keyword_matches})")
                            break

            # Check broad categories (require strict keyword filtering)
            if not include and active_broad_paths:
                for broad_path in active_broad_paths:
                    # Use exact match OR check if primary/secondary starts with broad_path
                    path_match = (
                        primary_path == broad_path or
                        secondary_path == broad_path or
                        primary_path.startswith(broad_path + " /") or
                        secondary_path.startswith(broad_path + " /")
                    )
                    if path_match:
                        # Strict filtering: require 3+ naval keywords
                        keyword_matches = sum(1 for kw in ADJACENT_CATEGORY_KEYWORDS.get(broad_path, [])
                                            if kw in title_lower)
                        if keyword_matches >= 3:
                            category_type = "broad"
                            include = True
                            logger.debug(f"Broad match: {title[:50]} -> {broad_path} (keywords: {keyword_matches})")
                            break

            # Fallback: check for naval keywords in title (original logic)
            if not include:
                # Check for old-style naval BISAC matches
                is_naval_bisac = any(term in path for path in [primary_path, secondary_path]
                                    for term in ['Naval', 'Maritime', 'Sea Stories', 'Ships'])

                # Count naval keyword matches in title
                title_naval_count = sum(1 for kw in naval_keywords if kw in title_lower)

                if is_naval_bisac or title_naval_count >= 2:
                    category_type = "keyword_only"
                    include = True

            # Add to collection if included
            if include:
                naval_title = NavalTitle(
                    book_id=book_id,
                    title=title,
                    publication_year=c.get('publication_year'),
                    bisac_code=c.get('primary_bisac', ''),
                    bisac_path=primary_path,
                    confidence=confidence,
                    matched_keywords=keywords
                )

                # Analyze and compute features
                self._analyze_title(naval_title)
                self.titles[book_id] = naval_title
                self.category_sources[book_id] = category_type
                stats[category_type] += 1
            else:
                stats["rejected"] += 1

        logger.info(f"Loaded {len(self.titles)} naval titles")
        logger.info(f"  Core categories: {stats['core']}")
        logger.info(f"  Adjacent categories: {stats['adjacent']}")
        logger.info(f"  Broad categories: {stats['broad']}")
        logger.info(f"  Keyword-only matches: {stats['keyword_only']}")
        logger.info(f"  Rejected: {stats['rejected']}")

        return len(self.titles)

    def _analyze_title(self, title: NavalTitle):
        """Analyze a single title and compute its feature vector."""
        title_lower = title.title.lower()

        # Check if this is juvenile fiction (penalize heavily)
        title._is_juvenile = any(ind in title_lower for ind in JUVENILE_INDICATORS)

        # Check if this is a false positive (e.g., "worship" matching "ship")
        title._is_false_positive = any(fp in title_lower for fp in FALSE_POSITIVE_EXCLUSIONS)

        # Determine naval era
        title.naval_era = self._classify_naval_era(title_lower, title.publication_year)

        # Determine content type
        title.content_type = self._classify_content_type(title_lower)

        # Override content type for juvenile fiction
        if title._is_juvenile:
            title.content_type = "juvenile_fiction"

        # Determine geographic focus
        title.geographic_focus = self._classify_geographic(title_lower)

        # Determine technology focus
        title.technology_focus = self._classify_technology(title_lower)

        # Compute conflict intensity
        title.conflict_intensity = self._compute_conflict_intensity(title_lower)

        # Compute keyword richness
        title.keyword_richness = self._compute_keyword_richness(title_lower)

        # Build 8-dimensional feature vector
        title.features = self._build_feature_vector(title)

    def _classify_naval_era(self, title_lower: str, pub_year: Optional[int]) -> str:
        """Classify the naval era the content relates to."""
        # Era-specific keywords
        era_keywords = {
            "age_of_sail": ["sail", "frigate", "ship of the line", "nelson", "trafalgar", "1805", "1812"],
            "transition": ["steam frigate", "paddle", "1850s", "1860s"],
            "ironclad": ["ironclad", "monitor", "merrimac", "civil war", "1861", "1865"],
            "pre_dreadnought": ["spanish-american", "santiago", "manila bay", "1898", "russo-japanese", "tsushima"],
            "dreadnought": ["dreadnought", "jutland", "1914", "1916", "1918", "great war", "world war i"],
            "interwar": ["treaty", "washington", "1920s", "1930s"],
            "wwii_plus": ["pearl harbor", "midway", "1941", "1942", "1943", "1944", "1945", "world war ii"],
        }

        for era, keywords in era_keywords.items():
            if any(kw in title_lower for kw in keywords):
                return era

        # Use publication year as fallback
        if pub_year:
            for era, (start, end, _, _) in NAVAL_ERAS.items():
                if start <= pub_year <= end:
                    return era

        return "unknown"

    def _classify_content_type(self, title_lower: str) -> str:
        """Classify the content type of the title."""
        # Check for biography first (often indicated by "Life of", "Admiral", etc.)
        if any(kw in title_lower for kw in ["life of", "memoirs of", "admiral ", "commodore "]):
            return "biography"

        # Check for memoir
        if any(kw in title_lower for kw in ["my ", "memoir", "reminiscences", "recollections"]):
            return "memoir"

        # Check for history
        if any(kw in title_lower for kw in ["history of", "naval history", "naval operations", "chronicle"]):
            return "history"

        # Check for operations/battle accounts
        if any(kw in title_lower for kw in ["battle of", "operations", "campaign", "blockade", "siege"]):
            return "operations"

        # Check for technical
        if any(kw in title_lower for kw in ["manual", "seamanship", "navigation", "gunnery", "treatise"]):
            return "technical"

        # Check for voyage/expedition
        if any(kw in title_lower for kw in ["voyage", "cruise", "expedition", "travels", "journal"]):
            return "voyage"

        # Check for fiction (general)
        if any(kw in title_lower for kw in ["novel", "tale", "romance"]):
            return "fiction"

        # Default - could be history or unknown
        return "unknown"

    def _classify_geographic(self, title_lower: str) -> str:
        """Classify the geographic focus."""
        for region, keywords in GEOGRAPHIC_FOCUS.items():
            if any(kw in title_lower for kw in keywords):
                return region
        return "global"

    def _classify_technology(self, title_lower: str) -> str:
        """Classify the technology focus."""
        scores = {}
        for tech, keywords in TECH_FOCUS.items():
            scores[tech] = sum(1 for kw in keywords if kw in title_lower)

        if max(scores.values()) == 0:
            return "mixed"
        return max(scores, key=scores.get)

    def _compute_conflict_intensity(self, title_lower: str) -> float:
        """Compute conflict intensity score (0-1)."""
        high_conflict = ["war", "battle", "combat", "engagement", "action", "attack",
                        "bombardment", "siege", "campaign", "offensive"]
        medium_conflict = ["patrol", "blockade", "pursuit", "chase", "encounter"]
        low_conflict = ["cruise", "voyage", "exploration", "survey", "training"]

        high_count = sum(1 for kw in high_conflict if kw in title_lower)
        medium_count = sum(1 for kw in medium_conflict if kw in title_lower)
        low_count = sum(1 for kw in low_conflict if kw in title_lower)

        if high_count > 0:
            return min(0.7 + high_count * 0.1, 1.0)
        elif medium_count > 0:
            return 0.4 + medium_count * 0.1
        elif low_count > 0:
            return 0.2
        return 0.3  # Default moderate

    def _compute_keyword_richness(self, title_lower: str) -> float:
        """Compute naval keyword richness score (0-1)."""
        matches = sum(1 for kw in HIGH_VALUE_KEYWORDS if kw in title_lower)
        # Normalize: 0 matches = 0.1, 5+ matches = 1.0
        return min(0.1 + matches * 0.18, 1.0)

    def _build_feature_vector(self, title: NavalTitle) -> np.ndarray:
        """
        Build 8-dimensional feature vector for RKHS analysis.

        Dimensions:
        0: Publication Era (normalized 1500-1920)
        1: Naval Era (from NAVAL_ERAS)
        2: Content Type (memoir=0.2, history=0.4, technical=0.6, fiction=0.8, other=0.5)
        3: Geographic Focus (atlantic=0.25, pacific=0.5, arctic=0.75, global=1.0)
        4: Technology Focus (sail=0.2, steam=0.4, submarine=0.6, aviation=0.8, ironclad=0.5)
        5: Conflict Intensity (already 0-1)
        6: Page Count Estimate (based on title word count, normalized)
        7: Keyword Richness (already 0-1)
        """
        features = np.zeros(8)

        # Dim 0: Publication Era
        if title.publication_year:
            features[0] = min(max((title.publication_year - 1500) / 500, 0), 1)
        else:
            features[0] = 0.5

        # Dim 1: Naval Era
        era_values = {
            "age_of_sail": 0.15, "transition": 0.3, "ironclad": 0.45,
            "pre_dreadnought": 0.6, "dreadnought": 0.75, "interwar": 0.9,
            "wwii_plus": 0.95, "unknown": 0.5
        }
        features[1] = era_values.get(title.naval_era, 0.5)

        # Dim 2: Content Type
        type_values = {
            "memoir": 0.2, "biography": 0.3, "history": 0.4, "operations": 0.5,
            "technical": 0.6, "voyage": 0.7, "fiction": 0.8, "unknown": 0.5
        }
        features[2] = type_values.get(title.content_type, 0.5)

        # Dim 3: Geographic Focus
        geo_values = {"atlantic": 0.25, "pacific": 0.5, "arctic": 0.75, "global": 1.0}
        features[3] = geo_values.get(title.geographic_focus, 0.5)

        # Dim 4: Technology Focus
        tech_values = {"sail": 0.2, "steam": 0.4, "ironclad": 0.5, "submarine": 0.6, "aviation": 0.8, "mixed": 0.5}
        features[4] = tech_values.get(title.technology_focus, 0.5)

        # Dim 5: Conflict Intensity
        features[5] = title.conflict_intensity

        # Dim 6: Page Count Estimate (proxy from title word count)
        word_count = len(title.title.split())
        features[6] = min(word_count / 20, 1.0)  # Long titles often indicate longer works

        # Dim 7: Keyword Richness
        features[7] = title.keyword_richness

        return features

    def compute_similarity_matrix(self) -> np.ndarray:
        """
        Compute the RKHS Gram matrix using cosine kernel.

        Returns:
            n x n similarity matrix
        """
        if not self.titles:
            logger.error("No titles loaded")
            return np.array([])

        title_list = list(self.titles.values())
        n = len(title_list)

        logger.info(f"Computing {n}x{n} Gram matrix...")

        # Collect feature vectors
        vectors = [t.features for t in title_list if t.features is not None]

        if RKHS_AVAILABLE:
            self.gram_matrix = compute_gram_matrix(vectors, kernel_type="cosine")
        else:
            # Fallback: manual cosine similarity
            self.gram_matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(i, n):
                    vi, vj = vectors[i], vectors[j]
                    norm_i, norm_j = np.linalg.norm(vi), np.linalg.norm(vj)
                    if norm_i > 0 and norm_j > 0:
                        sim = np.dot(vi, vj) / (norm_i * norm_j)
                    else:
                        sim = 0
                    self.gram_matrix[i, j] = sim
                    self.gram_matrix[j, i] = sim

        logger.info(f"Gram matrix computed. Mean similarity: {np.mean(self.gram_matrix):.3f}")
        return self.gram_matrix

    def cluster_titles(self, n_clusters: int = 15) -> List[NavalCluster]:
        """
        Perform spectral clustering on the Gram matrix.

        Args:
            n_clusters: Number of clusters to create

        Returns:
            List of NavalCluster objects
        """
        if self.gram_matrix is None:
            self.compute_similarity_matrix()

        try:
            from sklearn.cluster import SpectralClustering
        except ImportError:
            logger.warning("sklearn not available, using simple k-means fallback")
            return self._simple_clustering(n_clusters)

        logger.info(f"Performing spectral clustering into {n_clusters} clusters...")

        # Ensure matrix is positive semi-definite for spectral clustering
        gram_psd = self.gram_matrix.copy()
        gram_psd = (gram_psd + gram_psd.T) / 2  # Ensure symmetry
        min_eig = np.min(np.real(np.linalg.eigvals(gram_psd)))
        if min_eig < 0:
            gram_psd -= min_eig * np.eye(gram_psd.shape[0]) * 1.01

        clustering = SpectralClustering(
            n_clusters=n_clusters,
            affinity='precomputed',
            random_state=42
        )

        labels = clustering.fit_predict(gram_psd)

        # Assign cluster IDs to titles
        title_list = list(self.titles.values())
        for i, title in enumerate(title_list):
            title.cluster_id = int(labels[i])

        # Build cluster objects
        self.clusters = []
        for cluster_id in range(n_clusters):
            members = [t.book_id for t in title_list if t.cluster_id == cluster_id]
            if not members:
                continue

            member_titles = [self.titles[m] for m in members]

            # Compute centroid
            centroid = np.mean([t.features for t in member_titles], axis=0)

            # Determine dominant characteristics
            era_counts = Counter(t.naval_era for t in member_titles)
            type_counts = Counter(t.content_type for t in member_titles)

            dominant_era = era_counts.most_common(1)[0][0]
            dominant_type = type_counts.most_common(1)[0][0]

            # Generate cluster name
            name = self._generate_cluster_name(dominant_era, dominant_type, member_titles)

            cluster = NavalCluster(
                cluster_id=cluster_id,
                name=name,
                description=f"{dominant_era.replace('_', ' ').title()} {dominant_type}",
                centroid=centroid,
                member_ids=members,
                coverage_density=len(members) / len(self.titles),
                dominant_era=dominant_era,
                dominant_type=dominant_type
            )

            # Assign cluster name to member titles
            for t in member_titles:
                t.cluster_name = name

            self.clusters.append(cluster)

        logger.info(f"Created {len(self.clusters)} clusters")
        return self.clusters

    def _generate_cluster_name(self, era: str, content_type: str, members: List[NavalTitle]) -> str:
        """Generate a descriptive name for a cluster."""
        era_names = {
            "age_of_sail": "Age of Sail",
            "transition": "Steam Transition",
            "ironclad": "Ironclad Era",
            "pre_dreadnought": "Pre-Dreadnought",
            "dreadnought": "Dreadnought Era",
            "interwar": "Interwar Period",
            "wwii_plus": "Modern Naval",
            "unknown": "General"
        }

        type_names = {
            "memoir": "Memoirs",
            "biography": "Biographies",
            "history": "Histories",
            "operations": "Operations",
            "technical": "Technical",
            "voyage": "Voyages",
            "fiction": "Fiction",
            "unknown": "Works"
        }

        era_name = era_names.get(era, "Naval")
        type_name = type_names.get(content_type, "Works")

        return f"{era_name} {type_name}"

    def _simple_clustering(self, n_clusters: int) -> List[NavalCluster]:
        """Fallback clustering when sklearn is not available."""
        # Simple era-based clustering
        title_list = list(self.titles.values())

        clusters_by_era = defaultdict(list)
        for t in title_list:
            clusters_by_era[t.naval_era].append(t.book_id)

        self.clusters = []
        for i, (era, members) in enumerate(clusters_by_era.items()):
            cluster = NavalCluster(
                cluster_id=i,
                name=f"{era.replace('_', ' ').title()} Cluster",
                description=era,
                centroid=np.zeros(8),
                member_ids=members,
                coverage_density=len(members) / len(self.titles),
                dominant_era=era,
                dominant_type="mixed"
            )
            self.clusters.append(cluster)

        return self.clusters

    def compute_republication_scores(self):
        """
        Compute republication scores for all titles.

        Score formula:
            0.30 × Modern_Interest_Alignment +
            0.25 × Content_Quality (BISAC confidence) +
            0.20 × White_Space_Value (uniqueness) +
            0.15 × Page_Count_Suitability +
            0.10 × Transform_Feasibility
        """
        logger.info("Computing republication scores...")

        # Compute white space values based on cluster density
        cluster_density = {}
        for cluster in self.clusters:
            cluster_density[cluster.cluster_id] = cluster.coverage_density

        for title in self.titles.values():
            # Modern Interest Alignment (0-1)
            title.modern_interest_alignment = self._compute_interest_alignment(title)

            # Content Quality = BISAC confidence
            content_quality = title.confidence

            # White Space Value = inverse of cluster density (rare topics more valuable)
            if title.cluster_id >= 0:
                density = cluster_density.get(title.cluster_id, 0.5)
                title.white_space_value = 1.0 - min(density * 5, 0.9)  # Scale up, cap at 0.9
            else:
                title.white_space_value = 0.5

            # Page Count Suitability (prefer medium-length works)
            # Use word count in title as proxy
            word_count = len(title.title.split())
            if 5 <= word_count <= 15:
                page_suitability = 0.8
            elif 3 <= word_count <= 20:
                page_suitability = 0.6
            else:
                page_suitability = 0.4

            # Transform Feasibility
            title.transform_feasibility = self._compute_transform_feasibility(title)

            # Final score
            title.republication_score = (
                0.30 * title.modern_interest_alignment +
                0.25 * content_quality +
                0.20 * title.white_space_value +
                0.15 * page_suitability +
                0.10 * title.transform_feasibility
            )

        logger.info("Republication scores computed")

    def _compute_interest_alignment(self, title: NavalTitle) -> float:
        """Compute alignment with modern naval history interests."""
        title_lower = title.title.lower()

        # Heavily penalize juvenile fiction - not a good fit for W&N imprint
        if getattr(title, '_is_juvenile', False):
            return 0.15  # Low but not zero

        # Check for high-value topics
        interest_matches = []

        if any(kw in title_lower for kw in ["submarine", "u-boat", "torpedo"]):
            interest_matches.append(self.modern_interests.get("submarine_warfare", 0.8))

        if any(kw in title_lower for kw in ["pearl harbor", "hawaii"]):
            interest_matches.append(self.modern_interests.get("pearl_harbor", 1.0))

        if any(kw in title_lower for kw in ["jutland", "great war", "1914", "1918"]):
            interest_matches.append(self.modern_interests.get("wwi_naval", 0.9))

        if any(kw in title_lower for kw in ["dreadnought", "battleship"]):
            interest_matches.append(self.modern_interests.get("dreadnought_era", 0.85))

        if any(kw in title_lower for kw in ["civil war", "monitor", "ironclad", "1861", "1865"]):
            interest_matches.append(self.modern_interests.get("us_civil_war_naval", 0.85))

        if any(kw in title_lower for kw in ["nelson", "trafalgar", "age of sail"]):
            interest_matches.append(self.modern_interests.get("nelson_era", 0.8))

        if any(kw in title_lower for kw in ["1812", "war of 1812"]):
            interest_matches.append(self.modern_interests.get("war_of_1812", 0.75))

        if any(kw in title_lower for kw in ["privateer", "commerce raider"]):
            interest_matches.append(self.modern_interests.get("privateers_commerce_raiding", 0.75))

        if any(kw in title_lower for kw in ["arctic", "polar", "north pole"]):
            interest_matches.append(self.modern_interests.get("arctic_exploration", 0.7))

        if interest_matches:
            return max(interest_matches)

        # Default based on content type
        type_defaults = {
            "history": 0.5, "operations": 0.5, "memoir": 0.45,
            "biography": 0.4, "technical": 0.4, "voyage": 0.35, "fiction": 0.3
        }
        return type_defaults.get(title.content_type, 0.3)

    def _compute_transform_feasibility(self, title: NavalTitle) -> float:
        """Compute feasibility of applying Story Operators transforms."""
        # Heavily penalize juvenile fiction - not suitable for W&N imprint
        if getattr(title, '_is_juvenile', False):
            return 0.1

        # Higher for content types that transform well
        type_feasibility = {
            "memoir": 0.9,      # Great for novelization, temporal shift
            "history": 0.85,   # Good for annotated edition
            "biography": 0.8,  # Good for temporal shift
            "operations": 0.75, # Good for arc expansion
            "voyage": 0.7,     # Good for novelization
            "technical": 0.6,  # Annotated edition only
            "fiction": 0.5,    # Limited transforms needed
            "juvenile_fiction": 0.1,  # Not suitable for W&N
            "unknown": 0.5
        }
        return type_feasibility.get(title.content_type, 0.5)

    def assign_transforms(self):
        """Assign recommended Story Operators transforms to each title."""
        logger.info("Assigning transform recommendations...")

        for title in self.titles.values():
            content_type = title.content_type

            # Select primary transform based on content type
            if content_type == "memoir":
                title.primary_transform = "novelization"
                title.secondary_transform = "temporal_shift"
            elif content_type == "biography":
                title.primary_transform = "temporal_shift"
                title.secondary_transform = "annotated_edition"
            elif content_type == "history":
                title.primary_transform = "annotated_edition"
                title.secondary_transform = "synthesis"
            elif content_type == "operations":
                title.primary_transform = "arc_expansion"
                title.secondary_transform = "annotated_edition"
            elif content_type == "technical":
                title.primary_transform = "annotated_edition"
                title.secondary_transform = "temporal_shift"
            elif content_type == "voyage":
                title.primary_transform = "novelization"
                title.secondary_transform = "arc_expansion"
            else:
                title.primary_transform = "annotated_edition"
                title.secondary_transform = "temporal_shift"

            # Generate proposed title
            title.proposed_title = self._generate_proposed_title(title)

    def _generate_proposed_title(self, title: NavalTitle) -> str:
        """Generate a proposed modern title for republication."""
        original = title.title

        # Remove common PG-19 artifacts
        clean = re.sub(r'\s+by\s+[A-Z][a-z]+.*$', '', original)
        clean = re.sub(r'\s+Vol\.?\s*\d+.*$', '', clean, flags=re.IGNORECASE)
        clean = re.sub(r'\s+Volume\s*\d+.*$', '', clean, flags=re.IGNORECASE)

        # Add modern framing based on transform
        transform = title.primary_transform

        if transform == "annotated_edition":
            if "annotated" not in clean.lower():
                return f"{clean}: An Annotated Edition"
        elif transform == "novelization":
            if not clean.endswith(":"):
                return f"{clean}: A Narrative History"
        elif transform == "temporal_shift":
            return f"{clean} for Modern Readers"
        elif transform == "arc_expansion":
            return f"The Complete {clean}"
        elif transform == "synthesis":
            return clean  # Keep original for synthesis

        return clean

    def get_top_candidates(
        self,
        n: int = 100,
        thresholds: Optional[QualityThresholds] = None
    ) -> List[NavalTitle]:
        """
        Get top N republication candidates with configurable quality thresholds.

        Ensures diversity across:
        - Naval eras
        - Content types
        - Transform types
        - Geographic regions

        Args:
            n: Number of candidates to return
            thresholds: Quality thresholds (uses self.thresholds if None)

        Returns:
            List of top candidates meeting threshold criteria
        """
        if thresholds is None:
            thresholds = self.thresholds

        # Apply quality thresholds
        eligible_titles = []
        for t in self.titles.values():
            # Exclude juvenile fiction if configured
            if thresholds.exclude_juvenile and getattr(t, '_is_juvenile', False):
                continue

            # Exclude false positives if configured
            if thresholds.exclude_false_positives and getattr(t, '_is_false_positive', False):
                continue

            # Apply score thresholds
            if t.republication_score < thresholds.min_republication_score:
                continue

            if t.modern_interest_alignment < thresholds.min_modern_interest:
                continue

            if t.keyword_richness < thresholds.min_keyword_richness:
                continue

            # Skip juvenile fiction content type
            if t.content_type == "juvenile_fiction":
                continue

            eligible_titles.append(t)

        logger.info(f"Eligible titles after threshold filtering: {len(eligible_titles)}")

        # Sort by republication score
        sorted_titles = sorted(
            eligible_titles,
            key=lambda t: t.republication_score,
            reverse=True
        )

        # Track diversity
        era_counts = defaultdict(int)
        type_counts = defaultdict(int)
        transform_counts = defaultdict(int)

        # Minimum diversity targets
        min_per_era = 5
        min_per_type = 5
        min_per_transform = 5

        candidates = []

        # First pass: ensure diversity minimums
        for title in sorted_titles:
            if len(candidates) >= n:
                break

            era = title.naval_era
            ctype = title.content_type
            transform = title.primary_transform

            # Check if we need more from this category
            need_era = era_counts[era] < min_per_era
            need_type = type_counts[ctype] < min_per_type
            need_transform = transform_counts[transform] < min_per_transform

            if need_era or need_type or need_transform:
                candidates.append(title)
                era_counts[era] += 1
                type_counts[ctype] += 1
                transform_counts[transform] += 1

        # Second pass: fill remaining slots with highest scores
        for title in sorted_titles:
            if len(candidates) >= n:
                break
            if title not in candidates:
                candidates.append(title)
                era_counts[title.naval_era] += 1
                type_counts[title.content_type] += 1
                transform_counts[title.primary_transform] += 1

        logger.info(f"Selected {len(candidates)} candidates")
        logger.info(f"Era distribution: {dict(era_counts)}")
        logger.info(f"Type distribution: {dict(type_counts)}")

        return candidates

    def generate_outputs(self, candidates: List[NavalTitle]):
        """Generate all output files."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 1. CSV of candidates
        self._generate_csv(candidates)

        # 2. Executive summary
        self._generate_executive_summary(candidates)

        # 3. Transform recommendations
        self._generate_transform_recommendations(candidates)

        # 4. White space analysis
        self._generate_whitespace_analysis()

        # 5. JSON export for visualization
        self._generate_json_export(candidates)

        # 6. RKHS semantic map visualization
        self._generate_visualization(candidates)

        logger.info(f"All outputs generated in {self.output_dir}")

    def _generate_visualization(self, candidates: List[NavalTitle]):
        """Generate RKHS semantic map visualization."""
        try:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt
            from sklearn.decomposition import PCA
        except ImportError:
            logger.warning("matplotlib/sklearn not available, skipping visualization")
            return

        # Extract features for candidates
        features = np.array([t.features for t in candidates if t.features is not None])
        if len(features) < 10:
            logger.warning("Not enough features for visualization")
            return

        # Reduce to 2D using PCA
        pca = PCA(n_components=2)
        coords_2d = pca.fit_transform(features)

        # Create figure
        fig, ax = plt.subplots(figsize=(14, 10))

        # Color by naval era
        era_colors = {
            "age_of_sail": "#1f77b4",      # Blue
            "transition": "#ff7f0e",        # Orange
            "ironclad": "#2ca02c",          # Green
            "pre_dreadnought": "#d62728",   # Red
            "dreadnought": "#9467bd",       # Purple
            "interwar": "#8c564b",          # Brown
            "wwii_plus": "#e377c2",         # Pink
            "unknown": "#7f7f7f"            # Gray
        }

        # Size by republication score
        sizes = [50 + t.republication_score * 200 for t in candidates]

        # Plot each point
        for i, t in enumerate(candidates):
            color = era_colors.get(t.naval_era, "#7f7f7f")
            ax.scatter(coords_2d[i, 0], coords_2d[i, 1],
                      c=color, s=sizes[i], alpha=0.7, edgecolors='white', linewidth=0.5)

        # Add labels for top 15 candidates
        for i, t in enumerate(candidates[:15]):
            short_title = t.title[:30] + "..." if len(t.title) > 30 else t.title
            ax.annotate(short_title, (coords_2d[i, 0], coords_2d[i, 1]),
                       fontsize=7, alpha=0.8, ha='left', va='bottom',
                       xytext=(5, 5), textcoords='offset points')

        # Legend
        legend_elements = []
        for era, color in era_colors.items():
            if era != "unknown":
                label = era.replace('_', ' ').title()
                legend_elements.append(plt.scatter([], [], c=color, s=100, label=label))

        ax.legend(handles=legend_elements, loc='upper right', title='Naval Era')

        # Labels and title
        ax.set_xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        ax.set_ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        ax.set_title('Naval History Republication Candidates\nRKHS Semantic Map (100 Titles)',
                    fontsize=14, fontweight='bold')

        # Add subtitle with stats
        ax.text(0.02, 0.98, f'Total: {len(candidates)} candidates | Point size = republication score',
               transform=ax.transAxes, fontsize=9, verticalalignment='top', alpha=0.7)

        # Grid
        ax.grid(True, alpha=0.3)

        # Save
        viz_path = self.output_dir / "naval_298_rkhs_map.png"
        plt.tight_layout()
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"Generated: {viz_path}")

    def _generate_csv(self, candidates: List[NavalTitle]):
        """Generate CSV of top candidates."""
        import csv

        csv_path = self.output_dir / "naval_100_candidates.csv"

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'rank', 'book_id', 'title', 'year', 'confidence',
                'republication_score', 'modern_interest', 'white_space_value',
                'naval_era', 'content_type', 'primary_transform', 'secondary_transform',
                'proposed_title', 'cluster_name'
            ])

            for i, t in enumerate(candidates, 1):
                writer.writerow([
                    i, t.book_id, t.title, t.publication_year, f"{t.confidence:.3f}",
                    f"{t.republication_score:.3f}", f"{t.modern_interest_alignment:.3f}",
                    f"{t.white_space_value:.3f}", t.naval_era, t.content_type,
                    t.primary_transform, t.secondary_transform,
                    t.proposed_title, t.cluster_name
                ])

        logger.info(f"Generated: {csv_path}")

    def _generate_executive_summary(self, candidates: List[NavalTitle]):
        """Generate executive summary markdown."""
        summary_path = self.output_dir / "naval_republication_executive_summary.md"

        # Top 10 with details
        top_10 = candidates[:10]

        # Category breakdowns
        era_breakdown = Counter(t.naval_era for t in candidates)
        type_breakdown = Counter(t.content_type for t in candidates)
        transform_breakdown = Counter(t.primary_transform for t in candidates)

        with open(summary_path, 'w') as f:
            f.write("# Naval History Republication Analysis\n")
            f.write("## Executive Summary\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
            f.write(f"**Total Titles Analyzed:** {len(self.titles)}\n")
            f.write(f"**Top Candidates Selected:** {len(candidates)}\n\n")

            f.write("---\n\n")
            f.write("## Top 10 Highest-Value Candidates\n\n")

            for i, t in enumerate(top_10, 1):
                f.write(f"### {i}. {t.title}\n\n")
                f.write(f"- **Republication Score:** {t.republication_score:.3f}\n")
                f.write(f"- **Modern Interest:** {t.modern_interest_alignment:.3f}\n")
                f.write(f"- **Publication Year:** {t.publication_year or 'Unknown'}\n")
                f.write(f"- **Naval Era:** {t.naval_era.replace('_', ' ').title()}\n")
                f.write(f"- **Content Type:** {t.content_type.title()}\n")
                f.write(f"- **Recommended Transform:** {TRANSFORM_TYPES.get(t.primary_transform, {}).get('name', t.primary_transform)}\n")
                f.write(f"- **Proposed Title:** *{t.proposed_title}*\n\n")

            f.write("---\n\n")
            f.write("## Category Breakdown\n\n")

            f.write("### By Naval Era\n\n")
            f.write("| Era | Count | Percentage |\n")
            f.write("|-----|-------|------------|\n")
            for era, count in sorted(era_breakdown.items(), key=lambda x: -x[1]):
                pct = count / len(candidates) * 100
                f.write(f"| {era.replace('_', ' ').title()} | {count} | {pct:.1f}% |\n")

            f.write("\n### By Content Type\n\n")
            f.write("| Type | Count | Percentage |\n")
            f.write("|------|-------|------------|\n")
            for ctype, count in sorted(type_breakdown.items(), key=lambda x: -x[1]):
                pct = count / len(candidates) * 100
                f.write(f"| {ctype.title()} | {count} | {pct:.1f}% |\n")

            f.write("\n### By Transform Type\n\n")
            f.write("| Transform | Count | Percentage |\n")
            f.write("|-----------|-------|------------|\n")
            for transform, count in sorted(transform_breakdown.items(), key=lambda x: -x[1]):
                name = TRANSFORM_TYPES.get(transform, {}).get('name', transform)
                pct = count / len(candidates) * 100
                f.write(f"| {name} | {count} | {pct:.1f}% |\n")

            f.write("\n---\n\n")
            f.write("## Revenue Projection Notes\n\n")
            f.write("Based on Warships & Navies imprint historical performance:\n\n")
            f.write("- **Average POD Unit Revenue:** $8-12 per copy\n")
            f.write("- **Typical Annual Sales (naval history):** 50-200 units\n")
            f.write("- **High-Interest Topics Multiplier:** 2-5x baseline\n")
            f.write("- **Estimated Portfolio Revenue (100 titles):** $40,000-120,000/year\n\n")

            f.write("*Note: Actual revenue depends on marketing, pricing, and seasonal factors.*\n")

        logger.info(f"Generated: {summary_path}")

    def _generate_transform_recommendations(self, candidates: List[NavalTitle]):
        """Generate detailed transform recommendations."""
        rec_path = self.output_dir / "naval_transform_recommendations.md"

        with open(rec_path, 'w') as f:
            f.write("# Story Operators Transform Recommendations\n\n")
            f.write("Detailed recommendations for transforming PG-19 naval titles.\n\n")

            # Group by transform type
            by_transform = defaultdict(list)
            for t in candidates:
                by_transform[t.primary_transform].append(t)

            for transform, titles in sorted(by_transform.items(), key=lambda x: -len(x[1])):
                transform_info = TRANSFORM_TYPES.get(transform, {})
                f.write(f"## {transform_info.get('name', transform)}\n\n")
                f.write(f"**Description:** {transform_info.get('description', 'N/A')}\n\n")
                f.write(f"**Best For:** {', '.join(transform_info.get('best_for', []))}\n\n")
                f.write(f"**Count:** {len(titles)} titles\n\n")

                f.write("### Candidates\n\n")
                for t in titles[:20]:  # Show top 20 per transform
                    f.write(f"- **{t.title}** ({t.publication_year or 'Unknown'})\n")
                    f.write(f"  - Proposed: *{t.proposed_title}*\n")
                    f.write(f"  - Score: {t.republication_score:.3f}\n\n")

                if len(titles) > 20:
                    f.write(f"*...and {len(titles) - 20} more*\n\n")

                f.write("---\n\n")

        logger.info(f"Generated: {rec_path}")

    def _generate_whitespace_analysis(self):
        """Generate white space analysis report."""
        ws_path = self.output_dir / "naval_whitespace_analysis.md"

        with open(ws_path, 'w') as f:
            f.write("# Naval History White Space Analysis\n\n")
            f.write("Analysis of coverage gaps and opportunities in the PG-19 naval corpus.\n\n")

            f.write("## Cluster Coverage\n\n")
            f.write("| Cluster | Size | Density | Dominant Era | Dominant Type |\n")
            f.write("|---------|------|---------|--------------|---------------|\n")

            for cluster in sorted(self.clusters, key=lambda c: c.coverage_density):
                f.write(f"| {cluster.name} | {len(cluster.member_ids)} | {cluster.coverage_density:.3f} | ")
                f.write(f"{cluster.dominant_era.replace('_', ' ').title()} | {cluster.dominant_type.title()} |\n")

            f.write("\n## Under-Covered Areas (Opportunities)\n\n")

            sparse_clusters = [c for c in self.clusters if c.coverage_density < 0.05]
            for cluster in sparse_clusters:
                f.write(f"### {cluster.name}\n\n")
                f.write(f"- **Coverage Density:** {cluster.coverage_density:.3f} (sparse)\n")
                f.write(f"- **Titles:** {len(cluster.member_ids)}\n")
                f.write(f"- **Opportunity:** High uniqueness value for republication\n\n")

            f.write("\n## Over-Covered Areas (Saturated)\n\n")

            dense_clusters = [c for c in self.clusters if c.coverage_density > 0.15]
            for cluster in dense_clusters:
                f.write(f"### {cluster.name}\n\n")
                f.write(f"- **Coverage Density:** {cluster.coverage_density:.3f} (dense)\n")
                f.write(f"- **Titles:** {len(cluster.member_ids)}\n")
                f.write(f"- **Strategy:** Select only highest-quality candidates\n\n")

        logger.info(f"Generated: {ws_path}")

    def _generate_json_export(self, candidates: List[NavalTitle]):
        """Generate JSON export for visualization tools."""
        json_path = self.output_dir / "naval_analysis_data.json"

        data = {
            "metadata": {
                "generated": datetime.now().isoformat(),
                "total_analyzed": len(self.titles),
                "candidates_selected": len(candidates),
                "feature_dimensions": 8
            },
            "candidates": [
                {
                    "book_id": t.book_id,
                    "title": t.title,
                    "publication_year": t.publication_year,
                    "naval_era": t.naval_era,
                    "content_type": t.content_type,
                    "republication_score": round(t.republication_score, 4),
                    "modern_interest": round(t.modern_interest_alignment, 4),
                    "white_space_value": round(t.white_space_value, 4),
                    "primary_transform": t.primary_transform,
                    "proposed_title": t.proposed_title,
                    "cluster_id": t.cluster_id,
                    "cluster_name": t.cluster_name,
                    "features": t.features.tolist() if t.features is not None else []
                }
                for t in candidates
            ],
            "clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "name": c.name,
                    "description": c.description,
                    "member_count": len(c.member_ids),
                    "coverage_density": round(c.coverage_density, 4),
                    "dominant_era": c.dominant_era,
                    "dominant_type": c.dominant_type
                }
                for c in self.clusters
            ]
        }

        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Generated: {json_path}")

    def get_candidate_counts_at_thresholds(self) -> Dict[str, int]:
        """
        Get candidate counts at various threshold levels.

        Useful for calibrating slider positions in UI.

        Returns:
            Dict mapping threshold preset names to candidate counts
        """
        counts = {}

        # Test various threshold presets
        presets = {
            "permissive": QualityThresholds.permissive(),
            "default_100": QualityThresholds.default_100(),
            "strict": QualityThresholds.strict(),
        }

        # Also test various republication score thresholds
        score_thresholds = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

        for name, preset in presets.items():
            candidates = self.get_top_candidates(n=1000, thresholds=preset)
            counts[name] = len(candidates)

        for score in score_thresholds:
            threshold = QualityThresholds(min_republication_score=score)
            candidates = self.get_top_candidates(n=1000, thresholds=threshold)
            counts[f"score>={score}"] = len(candidates)

        return counts

    def run_full_analysis(
        self,
        top_n: int = 100,
        thresholds: Optional[QualityThresholds] = None
    ) -> List[NavalTitle]:
        """
        Run the complete analysis pipeline.

        Args:
            top_n: Number of top candidates to select
            thresholds: Quality thresholds (uses self.thresholds if None)

        Returns:
            List of top candidates
        """
        if thresholds is not None:
            self.thresholds = thresholds

        logger.info("=" * 60)
        logger.info("NAVAL HISTORY REPUBLICATION ANALYSIS")
        logger.info("=" * 60)
        logger.info(f"Thresholds: {self.thresholds.to_dict()}")

        # Phase 1: Load and analyze titles
        logger.info("\n[Phase 1] Loading naval titles (including adjacent categories)...")
        self.load_naval_titles()

        # Phase 2: Compute similarity matrix
        logger.info("\n[Phase 2] Computing RKHS similarity matrix...")
        self.compute_similarity_matrix()

        # Phase 3: Cluster titles
        logger.info("\n[Phase 3] Clustering titles...")
        self.cluster_titles(n_clusters=15)

        # Phase 4: Compute republication scores
        logger.info("\n[Phase 4] Computing republication scores...")
        self.compute_republication_scores()

        # Phase 5: Assign transforms
        logger.info("\n[Phase 5] Assigning transforms...")
        self.assign_transforms()

        # Phase 6: Select top candidates
        logger.info("\n[Phase 6] Selecting top candidates with quality thresholds...")
        candidates = self.get_top_candidates(n=top_n)

        # Phase 7: Generate outputs
        logger.info("\n[Phase 7] Generating outputs...")
        self.generate_outputs(candidates)

        # Log threshold calibration info
        logger.info("\n[Threshold Calibration]")
        counts = self.get_candidate_counts_at_thresholds()
        for name, count in sorted(counts.items()):
            logger.info(f"  {name}: {count} candidates")

        logger.info("\n" + "=" * 60)
        logger.info("ANALYSIS COMPLETE")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info("=" * 60)

        return candidates


def main():
    """Main entry point for command-line usage."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Naval History Republication Analyzer for Warships & Navies Imprint"
    )
    parser.add_argument("--analyze", action="store_true", help="Run full analysis")
    parser.add_argument("--top-n", type=int, default=100,
                       help="Number of top candidates (default: 100)")
    parser.add_argument("--output-dir", type=str, help="Override output directory")

    # Threshold options
    parser.add_argument("--min-score", type=float, default=0.45,
                       help="Minimum republication score (default: 0.45)")
    parser.add_argument("--min-confidence", type=float, default=0.3,
                       help="Minimum BISAC confidence (default: 0.3)")
    parser.add_argument("--include-adjacent", action="store_true",
                       help="Include naval-adjacent categories (expands corpus)")
    parser.add_argument("--include-broad", action="store_true",
                       help="Include broad categories with strict filtering")
    parser.add_argument("--preset", choices=["permissive", "default", "strict"],
                       help="Use threshold preset instead of individual options")

    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR

    # Build thresholds from args or preset
    if args.preset == "permissive":
        thresholds = QualityThresholds.permissive()
    elif args.preset == "strict":
        thresholds = QualityThresholds.strict()
    elif args.preset == "default":
        thresholds = QualityThresholds.default_100()
    else:
        thresholds = QualityThresholds(
            min_republication_score=args.min_score,
            min_confidence=args.min_confidence,
            include_adjacent_categories=args.include_adjacent,
            include_broad_categories=args.include_broad,
        )

    analyzer = NavalRepublicationAnalyzer(output_dir=output_dir, thresholds=thresholds)

    if args.analyze:
        candidates = analyzer.run_full_analysis(top_n=args.top_n)
        print(f"\nTop 10 candidates:")
        for i, c in enumerate(candidates[:10], 1):
            print(f"  {i}. [{c.republication_score:.3f}] {c.title[:60]}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
