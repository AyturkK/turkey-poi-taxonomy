"""Run a small side-by-side POI candidate extraction demo."""

import argparse
import sys
from collections.abc import Sequence

from poi_classifier.candidate_extraction import (
    FieldValueCandidateExtractor,
    NameNgramCandidateExtractor,
)
from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.models import POI, TermCandidate
from poi_classifier.paths import DATA_DIR

DEFAULT_ARCHIVE = DATA_DIR / "raw" / "anythingpoi_turkey_v0.1.zip"
DEFAULT_PARTITION = "Food_and_Beverage"


def _print_candidates(
    title: str,
    candidates: Sequence[TermCandidate],
    pois_by_id: dict[str, POI],
) -> None:
    print(f"\n{title}")
    if not candidates:
        print("  (no candidates at this support threshold)")
        return

    for candidate in candidates:
        print(f"  {candidate.label} - {len(candidate.poi_ids)} POIs")
        for poi_id in candidate.poi_ids[:3]:
            poi = pois_by_id[poi_id]
            print(f"    - {poi.name or '(unnamed)'} [{poi.id}]")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Inspect candidate sources; this is not a performance comparison."
    )
    parser.add_argument("--partition", default=DEFAULT_PARTITION)
    parser.add_argument("--sample-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-support", type=int, default=2)
    args = parser.parse_args()

    if not DEFAULT_ARCHIVE.is_file():
        parser.error(
            f"Dataset archive not found: {DEFAULT_ARCHIVE}. "
            "Place anythingpoi_turkey_v0.1.zip under data/raw/."
        )

    adapter = AnythingPOITurkeyAdapter(DEFAULT_ARCHIVE)
    samples = adapter.sample_per_partition(
        args.sample_size,
        seed=args.seed,
        partitions=[args.partition],
        columns=("cuisine",),
    )
    pois = samples[args.partition]
    pois_by_id = {poi.id: poi for poi in pois}

    print(f"Partition: {args.partition}")
    print(f"Sample: {len(pois)} POIs | seed={args.seed}")
    print("Fields used: name; raw dataset column 'cuisine'")
    print("Raw 'cuisine' values are source-mixed and may contain category labels.")
    print("Existing tier1/tier2 columns are not directly read.")

    name_candidates = NameNgramCandidateExtractor(
        min_support=args.min_support,
    ).extract(pois)
    cuisine_candidates = FieldValueCandidateExtractor(
        attribute_fields=("cuisine",),
        min_support=args.min_support,
    ).extract(pois)

    _print_candidates("Name n-gram candidates", name_candidates, pois_by_id)
    _print_candidates(
        "Raw 'cuisine' column values (unverified semantics)",
        cuisine_candidates,
        pois_by_id,
    )
    print("\nThese are unreviewed candidates, not validated categories or a taxonomy.")


if __name__ == "__main__":
    main()
