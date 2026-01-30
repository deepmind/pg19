#!/usr/bin/env python3
"""
Example: Naval History Republication Analysis

Shows how to:
1. Load naval titles from adjacent categories
2. Apply quality thresholds
3. Score candidates for republication potential
4. Recommend Story Operators transforms
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from naval_republication_analyzer import (
    NavalRepublicationAnalyzer,
    QualityThresholds,
    NAVAL_ADJACENT_CATEGORIES
)

print("=" * 70)
print("NAVAL HISTORY REPUBLICATION ANALYSIS")
print("=" * 70)

# Show available categories
print("\nNAVAL-ADJACENT CATEGORIES:")
print("-" * 40)
for cat_type, categories in NAVAL_ADJACENT_CATEGORIES.items():
    print(f"\n{cat_type.upper()}:")
    for cat in categories:
        print(f"  • {cat}")

# Configure thresholds
print("\n" + "=" * 70)
print("CONFIGURING QUALITY THRESHOLDS")
print("=" * 70)

thresholds = QualityThresholds(
    min_republication_score=0.45,
    min_confidence=0.3,
    include_adjacent_categories=True,
    include_broad_categories=False,
    exclude_juvenile=True,
    exclude_false_positives=True,
    min_adjacent_keywords=1
)

print(f"\nThreshold settings:")
for key, value in thresholds.to_dict().items():
    print(f"  {key}: {value}")

# Run analysis
print("\n" + "=" * 70)
print("RUNNING ANALYSIS")
print("=" * 70)

# Point to data directory
data_dir = Path(__file__).parent.parent / "data"

analyzer = NavalRepublicationAnalyzer(
    data_dir=data_dir,
    output_dir=Path(__file__).parent / "output",
    thresholds=thresholds
)

# Load titles
print("\n[1/4] Loading naval titles...")
count = analyzer.load_naval_titles()
print(f"      Loaded {count} titles")

# Compute similarity
print("\n[2/4] Computing RKHS similarity matrix...")
analyzer.compute_similarity_matrix()

# Cluster
print("\n[3/4] Clustering titles...")
analyzer.cluster_titles(n_clusters=12)

# Score
print("\n[4/4] Computing republication scores...")
analyzer.compute_republication_scores()
analyzer.assign_transforms()

# Get top candidates
candidates = analyzer.get_top_candidates(n=20)

# Display results
print("\n" + "=" * 70)
print("TOP 20 REPUBLICATION CANDIDATES")
print("=" * 70)

for i, t in enumerate(candidates, 1):
    print(f"\n{i}. {t.title[:60]}{'...' if len(t.title) > 60 else ''}")
    print(f"   Score: {t.republication_score:.3f} | Era: {t.naval_era} | Type: {t.content_type}")
    print(f"   Transform: {t.primary_transform} -> \"{t.proposed_title[:50]}...\"")

# Category breakdown
print("\n" + "=" * 70)
print("CATEGORY BREAKDOWN")
print("=" * 70)

from collections import Counter
era_counts = Counter(t.naval_era for t in candidates)
type_counts = Counter(t.content_type for t in candidates)

print("\nBy Naval Era:")
for era, count in era_counts.most_common():
    print(f"  {era:20} {count:3}")

print("\nBy Content Type:")
for ctype, count in type_counts.most_common():
    print(f"  {ctype:20} {count:3}")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
