# PG-19 BISAC Classification Tools

Community-contributed tools for classifying the PG-19 corpus using [BISAC subject headings](https://bisg.org/page/BISACSubjectCodes).

## Overview

This package provides:
1. **Dual-Method BISAC Classification** - Keyword matching + RKHS semantic embedding
2. **Gutenberg ID Mapping** - Maps PG-19 internal IDs to canonical Gutenberg numeric IDs
3. **RKHS Kernel Library** - Vector similarity functions for semantic analysis
4. **Genre-Specific Analyzers** - Example: Naval history republication analysis

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download pre-computed classification data
# (See Data Files section below)

# Run example
python examples/browse_categories.py
```

## Data Files

Pre-computed classification results are available for download:

| File | Size | Description | Download |
|------|------|-------------|----------|
| `pg19_bisac_classification_dual.json` | 15 MB | Full BISAC classification for 28,044 books | [Download](https://github.com/fredzannarbor/pg19-enhancements/releases/download/v1.0/pg19_bisac_classification_dual.json) |
| `book_id_to_gutenberg.json` | 870 KB | Maps PG-19 IDs to Gutenberg numeric IDs | [Download](https://github.com/fredzannarbor/pg19-enhancements/releases/download/v1.0/book_id_to_gutenberg.json) |

Place downloaded files in the `data/` directory.

### Regenerating Classification Data

To regenerate the classification from scratch:

```bash
# Requires PG-19 embeddings (see main PG-19 repo for download)
python src/pg19_bisac_classifier.py \
    --input /path/to/pg19_embeddings \
    --output data/pg19_bisac_classification_dual.json \
    --method dual
```

## Usage Examples

### 1. Browse Categories

```python
import json

with open('data/pg19_bisac_classification_dual.json') as f:
    data = json.load(f)

# Count books by category
from collections import Counter
categories = Counter()
for book in data['classifications']:
    path = book.get('primary_path', '')
    if path:
        categories[path.split(' / ')[0]] += 1

for cat, count in categories.most_common(10):
    print(f"{cat}: {count}")
```

### 2. Find Books by Subject

```python
# Find all naval history books
naval = [
    b for b in data['classifications']
    if 'Naval' in (b.get('primary_path') or '')
    and b.get('confidence', 0) >= 0.4
]
print(f"Found {len(naval)} naval history books")
```

### 3. Link to Project Gutenberg

```python
with open('data/book_id_to_gutenberg.json') as f:
    id_map = json.load(f)

book_id = 'pg19_becb3f5143ba'
gutenberg_id = id_map.get(book_id)  # "10"

# Generate Gutenberg URLs
synopsis = f"https://www.gutenberg.org/ebooks/{gutenberg_id}"
fulltext = f"https://www.gutenberg.org/ebooks/{gutenberg_id}.html.images"
```

### 4. Naval History Analysis

```python
from src.naval_republication_analyzer import (
    NavalRepublicationAnalyzer,
    QualityThresholds
)

thresholds = QualityThresholds(
    min_republication_score=0.45,
    include_adjacent_categories=True,
    exclude_juvenile=True
)

analyzer = NavalRepublicationAnalyzer(thresholds=thresholds)
candidates = analyzer.run_full_analysis(top_n=100)
```

## Classification Statistics

Top-level BISAC distribution in PG-19:

| Category | Books | Percentage |
|----------|-------|------------|
| FICTION | 8,247 | 29.4% |
| HISTORY | 4,891 | 17.4% |
| BIOGRAPHY & AUTOBIOGRAPHY | 2,103 | 7.5% |
| RELIGION | 1,847 | 6.6% |
| SCIENCE | 1,523 | 5.4% |
| SOCIAL SCIENCE | 1,341 | 4.8% |
| LITERARY CRITICISM | 1,287 | 4.6% |
| PHILOSOPHY | 1,156 | 4.1% |
| TRAVEL | 987 | 3.5% |
| POLITICAL SCIENCE | 823 | 2.9% |

## Classification Method

The dual-method classifier combines:

1. **Keyword Matching** (weight: 0.4)
   - Pattern-based rules matching title keywords to BISAC categories
   - High precision for well-defined subjects

2. **RKHS Semantic Embedding** (weight: 0.6)
   - Cosine similarity against BISAC category exemplar embeddings
   - Better coverage for ambiguous or complex titles

Final confidence score: `0.4 * keyword_score + 0.6 * rkhs_score`

## Files

```
bisac-classification/
├── src/
│   ├── pg19_bisac_classifier.py      # Main classifier
│   ├── kernels.py                     # RKHS kernel functions
│   ├── naval_republication_analyzer.py  # Genre-specific analyzer
│   └── genre_republication_registry.py  # Registry utilities
├── examples/
│   ├── browse_categories.py           # Category exploration
│   └── naval_analysis.py              # Republication analysis
├── data/                              # Downloaded data files
├── requirements.txt
└── README.md
```

## Contributing

Contributions welcome! Ideas for enhancement:
- Additional genre-specific analyzers
- Improved keyword patterns for edge cases
- Alternative embedding methods
- Visualization tools

## License

Apache 2.0 (same as PG-19)

## Citation

```bibtex
@misc{pg19_bisac,
  author = {Nimble Books LLC},
  title = {BISAC Classification Tools for PG-19},
  year = {2026},
  note = {Community contribution to deepmind/pg19}
}
```

## Acknowledgments

- [DeepMind PG-19](https://github.com/deepmind/pg19) - Original dataset
- [Project Gutenberg](https://www.gutenberg.org/) - Source texts
- [BISG BISAC](https://bisg.org/page/BISACSubjectCodes) - Subject classification standard
