"""Create reviewable term candidates and optional hierarchy proposals."""

import argparse
import csv
import json
from pathlib import Path

from poi_classifier.candidate_extraction.name_ngrams import (
    NameNgramCandidateExtractor,
)
from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.hierarchy.subsumption import SupportSubsumptionProposer
from poi_classifier.models import POI, TermCandidate
from poi_classifier.paths import DATA_DIR

DEFAULT_ARCHIVE = DATA_DIR / "raw" / "anythingpoi_turkey_v0.1.zip"
DEFAULT_OUTPUT_DIR = DATA_DIR / "interim" / "hierarchy-pilot"
DEFAULT_PARTITION = "Food_and_Beverage"
REVIEW_DECISIONS = {"yes", "no", "uncertain"}


def _write_candidate_review(
    path: Path,
    candidates: list[TermCandidate],
    pois_by_id: dict[str, POI],
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "candidate_id",
                "candidate_label",
                "support_count",
                "evidence_poi_ids",
                "evidence_poi_names",
                "place_type_candidate",
                "include_in_taxonomy",
                "review_notes",
                "annotator_id",
            ),
        )
        writer.writeheader()
        for candidate in candidates:
            writer.writerow(
                {
                    "candidate_id": candidate.id,
                    "candidate_label": candidate.label,
                    "support_count": len(candidate.poi_ids),
                    "evidence_poi_ids": ";".join(candidate.poi_ids),
                    "evidence_poi_names": " | ".join(
                        pois_by_id[poi_id].name or ""
                        for poi_id in candidate.poi_ids
                    ),
                    "place_type_candidate": "",
                    "include_in_taxonomy": "",
                    "review_notes": "",
                    "annotator_id": "",
                }
            )


def _load_approved_candidates(
    path: Path,
    candidates: list[TermCandidate],
) -> list[TermCandidate]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    expected = {candidate.id for candidate in candidates}
    decisions: dict[str, dict[str, str]] = {}
    for row in rows:
        candidate_id = (row.get("candidate_id") or "").strip()
        if not candidate_id or candidate_id in decisions:
            raise ValueError("Review file has a missing or duplicate candidate_id.")
        decisions[candidate_id] = {
            "place_type_candidate": (
                row.get("place_type_candidate") or ""
            ).strip().casefold(),
            "include_in_taxonomy": (
                row.get("include_in_taxonomy") or ""
            ).strip().casefold(),
        }

    if set(decisions) != expected:
        missing = len(expected - set(decisions))
        extra = len(set(decisions) - expected)
        raise ValueError(
            "Review file does not match the current candidate set "
            f"(missing={missing}, extra={extra}). Reuse the same sample and settings."
        )

    for candidate_id, decision in decisions.items():
        if decision["place_type_candidate"] not in REVIEW_DECISIONS:
            raise ValueError(
                f"Candidate {candidate_id} needs place_type_candidate: "
                "yes, no, or uncertain."
            )
        if decision["include_in_taxonomy"] not in REVIEW_DECISIONS:
            raise ValueError(
                f"Candidate {candidate_id} needs include_in_taxonomy: "
                "yes, no, or uncertain."
            )
        if (
            decision["place_type_candidate"] == "no"
            and decision["include_in_taxonomy"] == "yes"
        ):
            raise ValueError(
                f"Candidate {candidate_id} cannot be included when it is not "
                "a place-type candidate."
            )

    return [
        candidate
        for candidate in candidates
        if decisions[candidate.id]["place_type_candidate"] == "yes"
        and decisions[candidate.id]["include_in_taxonomy"] == "yes"
    ]


def _write_proposals(
    path: Path,
    candidates: list[TermCandidate],
    proposals,
    pois_by_id: dict[str, POI],
) -> None:
    candidate_by_id = {candidate.id: candidate for candidate in candidates}
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "parent_candidate_id",
                "parent_candidate",
                "child_candidate_id",
                "child_candidate",
                "parent_given_child",
                "child_given_parent",
                "shared_poi_ids",
                "shared_poi_names",
                "review_decision",
                "review_notes",
            ),
        )
        writer.writeheader()
        for proposal in proposals:
            parent = candidate_by_id[proposal.parent_candidate_id]
            child = candidate_by_id[proposal.child_candidate_id]
            writer.writerow(
                {
                    "parent_candidate_id": parent.id,
                    "parent_candidate": parent.label,
                    "child_candidate_id": child.id,
                    "child_candidate": child.label,
                    "parent_given_child": f"{proposal.parent_given_child:.4f}",
                    "child_given_parent": f"{proposal.child_given_parent:.4f}",
                    "shared_poi_ids": ";".join(proposal.shared_poi_ids),
                    "shared_poi_names": " | ".join(
                        pois_by_id[poi_id].name or ""
                        for poi_id in proposal.shared_poi_ids
                    ),
                    "review_decision": "",
                    "review_notes": "",
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract and review place-type candidates, then optionally propose "
            "hierarchy relations."
        )
    )
    parser.add_argument("--partition", default=DEFAULT_PARTITION)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--min-parent-given-child", type=float, default=0.8)
    parser.add_argument("--min-direction-margin", type=float, default=0.2)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reviewed-candidates",
        type=Path,
        help="Completed candidate review CSV from the previous run.",
    )
    args = parser.parse_args()

    if not DEFAULT_ARCHIVE.is_file():
        parser.error(
            f"Dataset archive not found: {DEFAULT_ARCHIVE}. "
            "Place anythingpoi_turkey_v0.1.zip under data/raw/."
        )

    adapter = AnythingPOITurkeyAdapter(DEFAULT_ARCHIVE)
    sample = adapter.sample_per_partition(
        args.sample_size,
        seed=args.seed,
        partitions=[args.partition],
        columns=(),
    )[args.partition]
    candidates = NameNgramCandidateExtractor(
        min_support=args.min_support,
    ).extract(sample)
    pois_by_id = {poi.id: poi for poi in sample}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    candidate_review_path = args.output_dir / "candidate-review.csv"
    if args.reviewed_candidates is None:
        if candidate_review_path.exists():
            parser.error(
                f"Candidate review file already exists: {candidate_review_path}. "
                "Move it aside or choose another --output-dir to avoid overwriting it."
            )
        _write_candidate_review(candidate_review_path, candidates, pois_by_id)
        approved_candidates = []
        proposals = []
    else:
        approved_candidates = _load_approved_candidates(
            args.reviewed_candidates,
            candidates,
        )
        proposals = SupportSubsumptionProposer(
            min_support=args.min_support,
            min_parent_given_child=args.min_parent_given_child,
            min_direction_margin=args.min_direction_margin,
        ).propose(approved_candidates)
        _write_proposals(
            args.output_dir / "hierarchy-proposals.csv",
            approved_candidates,
            proposals,
            pois_by_id,
        )

    manifest = {
        "experiment_id": "support-subsumption-hierarchy-pilot",
        "purpose": "Review candidate concepts before proposing hierarchy relations",
        "dataset": {
            "name": "AnythingPOI Turkey v0.1",
            "archive": "data/raw/anythingpoi_turkey_v0.1.zip",
        },
        "sampling": {
            "method": "reservoir sampling per Parquet partition",
            "partition": args.partition,
            "sample_size": len(sample),
            "seed": args.seed,
            "poi_ids": sorted(poi.id for poi in sample),
            "input_fields": ["name"],
        },
        "candidate_extraction": {
            "method": "name_ngrams",
            "min_support": args.min_support,
            "max_ngram_size": 4,
            "candidate_count": len(candidates),
        },
        "candidate_review": {
            "input": str(args.reviewed_candidates) if args.reviewed_candidates else None,
            "approved_candidate_count": len(approved_candidates),
            "review_template": str(candidate_review_path),
        },
        "relation_proposal": {
            "method": "support_subsumption" if args.reviewed_candidates else None,
            "min_support": args.min_support,
            "min_parent_given_child": args.min_parent_given_child,
            "min_direction_margin": args.min_direction_margin,
            "proposal_count": len(proposals),
        },
        "warning": "Proposed relations are hypotheses, not validated is-a edges.",
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Partition: {args.partition}")
    print(f"Sample: {len(sample)} POIs | seed={args.seed}")
    print(f"Term candidates: {len(candidates)}")
    print(f"Candidate review: {candidate_review_path}")
    if args.reviewed_candidates:
        print(f"Approved candidates: {len(approved_candidates)}")
        print(f"Relation proposals: {len(proposals)}")
        print(f"Proposal file: {args.output_dir / 'hierarchy-proposals.csv'}")
    else:
        print("No hierarchy proposals generated before candidate review.")
    print(f"Experiment manifest: {manifest_path}")


if __name__ == "__main__":
    main()
