#!/usr/bin/env python3
"""
Example: Browse BISAC categories in PG-19 corpus

Shows how to:
1. Load the classification data
2. Count books by category
3. Find books in specific categories
4. Link back to Project Gutenberg
"""

import json
from pathlib import Path
from collections import Counter

# Load data
data_dir = Path(__file__).parent.parent / "data"

print("Loading PG-19 BISAC classification...")
with open(data_dir / "pg19_bisac_classification_dual.json") as f:
    data = json.load(f)

with open(data_dir / "book_id_to_gutenberg.json") as f:
    gutenberg_map = json.load(f)

print(f"Loaded {len(data['classifications']):,} books\n")

# Count by top-level category
print("=" * 60)
print("TOP-LEVEL CATEGORY DISTRIBUTION")
print("=" * 60)

top_level = Counter()
for c in data['classifications']:
    path = c.get('primary_path', '')
    if path:
        top_level[path.split(' / ')[0]] += 1

for category, count in top_level.most_common(15):
    pct = count / len(data['classifications']) * 100
    print(f"  {category:40} {count:>6} ({pct:>5.1f}%)")

# Find naval history books
print("\n" + "=" * 60)
print("NAVAL HISTORY BOOKS (confidence >= 0.4)")
print("=" * 60)

naval_books = [
    c for c in data['classifications']
    if 'Naval' in (c.get('primary_path') or '')
    and c.get('confidence', 0) >= 0.4
]

print(f"Found {len(naval_books)} naval history books\n")
print("Top 10 by confidence:")

for book in sorted(naval_books, key=lambda x: -x['confidence'])[:10]:
    book_id = book.get('book_id', '')
    gutenberg_id = gutenberg_map.get(book_id, '')

    print(f"  [{book['confidence']:.2f}] {book['title'][:55]}...")
    if gutenberg_id:
        print(f"           -> https://www.gutenberg.org/ebooks/{gutenberg_id}")

# Find fiction by confidence
print("\n" + "=" * 60)
print("HIGH-CONFIDENCE FICTION (confidence >= 0.8)")
print("=" * 60)

fiction = [
    c for c in data['classifications']
    if c.get('primary_path', '').startswith('FICTION')
    and c.get('confidence', 0) >= 0.8
]

print(f"Found {len(fiction)} high-confidence fiction books\n")
print("Sample (first 10):")

for book in fiction[:10]:
    subgenre = book.get('primary_path', '').replace('FICTION / ', '')
    print(f"  {book['title'][:45]:45} | {subgenre[:25]}")

print("\n" + "=" * 60)
print("Done! See README.md for more examples.")
print("=" * 60)
