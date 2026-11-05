import csv
from pathlib import Path

import core.paths
from poi_classifier.models import POI


class MockPOIAdapter:
    def __init__(self, file_path : str | Path =core.paths.DATA_DIR / "pois.csv"):
        self.file_path = file_path

    def load(self) -> list[POI]:
        pois = []
        
        with open(self.file_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=",")

            for row in reader:
                pois.append(POI(
                    id=row["id"],
                    name=row["name"],
                ))

        return pois