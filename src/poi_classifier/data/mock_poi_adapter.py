import csv
from collections.abc import Iterator
from pathlib import Path

from poi_classifier.models import POI
from poi_classifier.paths import DATA_DIR


class MockPOIAdapter:
    def __init__(
        self,
        file_path: str | Path = DATA_DIR / "pois.csv",
    ) -> None:
        self.file_path = file_path

    def iter_pois(self) -> Iterator[POI]:
        with open(self.file_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=",")

            for row in reader:
                yield POI(
                    id=row["id"],
                    name=row["name"],
                )

    def load(self) -> list[POI]:
        """Load the small mock dataset into memory."""

        return list(self.iter_pois())
