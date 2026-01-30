"""
Genre Republication Registry

Registers the Genre Republication Analyzer with the B5K module health system
and provides integration points for the imprint creation pipeline.

Now includes QualityThresholds for configurable candidate filtering.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

logger = logging.getLogger(__name__)

# Re-export QualityThresholds for convenience
try:
    from codexes.modules.rkhs.naval_republication_analyzer import QualityThresholds
except ModuleNotFoundError:
    try:
        from .naval_republication_analyzer import QualityThresholds
    except ImportError:
        # Define a stub if import fails
        from dataclasses import dataclass

        @dataclass
        class QualityThresholds:
            min_republication_score: float = 0.45
            min_confidence: float = 0.3
            min_modern_interest: float = 0.0
            min_keyword_richness: float = 0.0
            exclude_juvenile: bool = True
            exclude_false_positives: bool = True
            min_adjacent_keywords: int = 2
            include_adjacent_categories: bool = True
            include_broad_categories: bool = False


# Module metadata for B5K registration
# Valid module_type values: 'core', 'pipeline', 'page', 'agent', 'skill'
GENRE_REPUBLICATION_MODULES = [
    {
        "module_id": "genre_republication_analyzer",
        "module_name": "Genre Republication Analyzer",
        "module_type": "pipeline",  # Analysis pipeline for republication discovery
        "module_path": "src/codexes/modules/rkhs/naval_republication_analyzer.py",
        "description": "RKHS-powered corpus analysis for republication candidate discovery",
        "depends_on": "rkhs_kernels,rkhs_embedder",
        "core_functions": [
            "load_titles",
            "compute_similarity_matrix",
            "cluster_titles",
            "compute_republication_scores",
            "assign_transforms",
            "get_top_candidates",
            "generate_outputs"
        ]
    },
    {
        "module_id": "rkhs_kernels",
        "module_name": "RKHS Kernel Library",
        "module_type": "core",  # Core mathematical infrastructure
        "module_path": "src/codexes/modules/rkhs/kernels.py",
        "description": "Story Operators kernel implementations (cosine, RBF, GAK)",
        "depends_on": None,
        "core_functions": [
            "cosine_kernel",
            "rbf_kernel",
            "compute_gram_matrix"
        ]
    },
    {
        "module_id": "rkhs_embedder",
        "module_name": "RKHS Embedder",
        "module_type": "core",  # Core embedding infrastructure
        "module_path": "src/codexes/modules/rkhs/rkhs_embedder.py",
        "description": "Semantic embedding for RKHS feature space construction",
        "depends_on": "rkhs_kernels",
        "core_functions": [
            "embed_text",
            "compute_similarity",
            "project_to_space"
        ]
    },
    {
        "module_id": "pg19_bisac_classifier",
        "module_name": "PG-19 BISAC Classifier",
        "module_type": "pipeline",  # Classification pipeline
        "module_path": "src/codexes/modules/rkhs/pg19_bisac_classifier.py",
        "description": "Dual-method BISAC classification for PG-19 corpus",
        "depends_on": "rkhs_embedder",
        "core_functions": [
            "classify_title",
            "get_high_confidence_titles",
            "filter_by_category"
        ]
    }
]


def register_modules_with_b5k() -> Dict[str, Any]:
    """
    Register Genre Republication Analyzer modules with B5K Command Center.

    Returns:
        Dict with registration results
    """
    try:
        from codexes.agents.b5k_data_manager import B5KDataManager, ModuleHealth
    except ModuleNotFoundError:
        from src.codexes.agents.b5k_data_manager import B5KDataManager, ModuleHealth

    results = {
        "registered": 0,
        "updated": 0,
        "errors": [],
        "modules": []
    }

    try:
        dm = B5KDataManager()
        now = datetime.now().isoformat()

        for module_info in GENRE_REPUBLICATION_MODULES:
            try:
                # Check if module file exists
                # Valid health_status values: 'operational', 'wip', 'broken', 'deprecated'
                # Path from repo root
                repo_root = Path(__file__).parent.parent.parent.parent.parent
                module_path = repo_root / module_info["module_path"]
                health_status = "operational" if module_path.exists() else "broken"

                module = ModuleHealth(
                    module_id=module_info["module_id"],
                    module_name=module_info["module_name"],
                    module_type=module_info["module_type"],
                    module_path=module_info["module_path"],
                    health_status=health_status,
                    last_check_at=now,
                    last_success_at=now if health_status == "operational" else None,
                    error_message=None if health_status == "operational" else "Module file not found",
                    error_count=0,
                    depends_on=module_info.get("depends_on"),
                    updated_at=now
                )

                # Check if already exists
                existing = dm.get_module(module_info["module_id"])

                dm.upsert_module(module)

                if existing:
                    results["updated"] += 1
                else:
                    results["registered"] += 1

                results["modules"].append({
                    "id": module_info["module_id"],
                    "name": module_info["module_name"],
                    "status": health_status,
                    "action": "updated" if existing else "registered"
                })

            except Exception as e:
                results["errors"].append(f"{module_info['module_id']}: {str(e)}")

    except FileNotFoundError:
        results["errors"].append("B5K database not found - run B5K setup first")
    except Exception as e:
        results["errors"].append(f"Database connection error: {str(e)}")

    logger.info(f"Module registration: {results['registered']} registered, {results['updated']} updated, {len(results['errors'])} errors")
    return results


def get_analyzer_for_imprint(imprint_id: str) -> Optional['NavalRepublicationAnalyzer']:
    """
    Get a configured Genre Republication Analyzer for a specific imprint.

    Args:
        imprint_id: The imprint to configure the analyzer for

    Returns:
        Configured analyzer instance or None
    """
    # Map imprint IDs to genre configurations
    IMPRINT_GENRE_CONFIGS = {
        "warships_and_navies": {
            "genre_keywords": [
                "naval", "navy", "ship", "submarine", "battleship",
                "dreadnought", "admiral", "captain", "sailor", "voyage",
                "maritime", "fleet", "torpedo", "cruiser", "destroyer"
            ],
            "false_positive_exclusions": [
                "worship", "worshipped", "worshipper", "fellowship",
                "friendship", "citizenship", "courtship"
            ],
            "output_dir": "output/reports/naval_republication"
        },
        "covert_globe": {
            "genre_keywords": [
                "spy", "espionage", "intelligence", "secret service",
                "agent", "conspiracy", "cipher", "code", "cryptograph"
            ],
            "false_positive_exclusions": [],
            "output_dir": "output/reports/espionage_republication"
        },
        # Add more imprint configurations as needed
    }

    config = IMPRINT_GENRE_CONFIGS.get(imprint_id)
    if not config:
        logger.warning(f"No genre republication config for imprint: {imprint_id}")
        return None

    try:
        from codexes.modules.rkhs.naval_republication_analyzer import NavalRepublicationAnalyzer
    except ModuleNotFoundError:
        from src.codexes.modules.rkhs.naval_republication_analyzer import NavalRepublicationAnalyzer

    return NavalRepublicationAnalyzer(
        classification_path=None,  # Uses default
        output_dir=Path(config["output_dir"])
    )


def run_republication_analysis(
    imprint_id: str,
    top_n: int = 100,
    generate_visualization: bool = True
) -> Dict[str, Any]:
    """
    Run genre republication analysis for an imprint.

    Args:
        imprint_id: The imprint to analyze
        top_n: Number of top candidates to select
        generate_visualization: Whether to generate RKHS map

    Returns:
        Analysis results including output file paths
    """
    analyzer = get_analyzer_for_imprint(imprint_id)
    if not analyzer:
        return {
            "success": False,
            "error": f"No analyzer configuration for imprint: {imprint_id}"
        }

    try:
        # Run the analysis pipeline
        analyzer.run_analysis()

        return {
            "success": True,
            "imprint_id": imprint_id,
            "candidates_count": len(analyzer.titles) if hasattr(analyzer, 'titles') else 0,
            "output_dir": str(analyzer.output_dir),
            "outputs": {
                "executive_summary": str(analyzer.output_dir / f"{imprint_id}_executive_summary.md"),
                "candidates_csv": str(analyzer.output_dir / f"{imprint_id}_100_candidates.csv"),
                "transform_recommendations": str(analyzer.output_dir / f"{imprint_id}_transform_recommendations.md"),
                "whitespace_analysis": str(analyzer.output_dir / f"{imprint_id}_whitespace_analysis.md"),
            }
        }
    except Exception as e:
        logger.error(f"Analysis failed for {imprint_id}: {e}")
        return {
            "success": False,
            "error": str(e)
        }


def get_module_info() -> List[Dict[str, Any]]:
    """
    Get information about Genre Republication modules for display.

    Returns:
        List of module info dicts
    """
    return [
        {
            "id": m["module_id"],
            "name": m["module_name"],
            "type": m["module_type"],
            "description": m["description"],
            "functions": m["core_functions"]
        }
        for m in GENRE_REPUBLICATION_MODULES
    ]


# Integration point for imprint creation pipeline
class RepublicationAnalysisStep:
    """
    Pipeline step for integrating republication analysis into imprint creation.
    """

    def __init__(self, imprint_id: str):
        self.imprint_id = imprint_id
        self.results = None

    def should_run(self) -> bool:
        """Check if this imprint supports republication analysis."""
        supported = {"warships_and_navies", "covert_globe", "nimble_books"}
        return self.imprint_id in supported

    def run(self, top_n: int = 100) -> Dict[str, Any]:
        """Execute the republication analysis step."""
        if not self.should_run():
            return {
                "skipped": True,
                "reason": f"Imprint {self.imprint_id} does not support republication analysis"
            }

        self.results = run_republication_analysis(self.imprint_id, top_n)
        return self.results

    def get_candidates_summary(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get summary of top N candidates from analysis results."""
        if not self.results or not self.results.get("success"):
            return []

        # Read candidates CSV if available
        import csv
        csv_path = Path(self.results.get("outputs", {}).get("candidates_csv", ""))
        if not csv_path.exists():
            return []

        candidates = []
        try:
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for i, row in enumerate(reader):
                    if i >= n:
                        break
                    candidates.append({
                        "rank": i + 1,
                        "title": row.get("title", ""),
                        "author": row.get("author", ""),
                        "year": row.get("publication_year", ""),
                        "score": row.get("republication_score", ""),
                        "transform": row.get("recommended_transform", "")
                    })
        except Exception as e:
            logger.warning(f"Could not read candidates CSV: {e}")

        return candidates


if __name__ == "__main__":
    # Register modules when run directly
    import json
    results = register_modules_with_b5k()
    print(json.dumps(results, indent=2))
