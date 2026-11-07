
import csv
from pathlib import Path

from poi_classifier.models import POI


def load_pois_from_csv(file_path: str | Path) -> list[POI]:
    """Load POIs from a CSV file."""
    pois = []

    with open(file_path, mode="r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {"id", "name"}
        actual_columns = set(reader.fieldnames or [])
        missing_columns = required_columns - actual_columns

        if missing_columns:
            raise ValueError(
                f"CSV is missing required columns: {sorted(missing_columns)}"
            )

        for row in reader:
            poi_id = (row.get("id") or "").strip()
            name = (row.get("name") or "").strip()
            category = (row.get("source_category") or "").strip() or None

            if not poi_id or not name:
                raise ValueError(
                    f"CSV contains a row with missing id or name: {row}"
                )

            pois.append(
                POI(
                    id=poi_id,
                    name=name,
                    source_categories=(
                        {"source_category": (category,)} if category else {}
                    ),
                )
            )

    return pois
