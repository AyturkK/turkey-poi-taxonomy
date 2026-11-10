"""Small, reproducible AnythingPOI sampling example."""

from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.paths import DATA_DIR


def main() -> None:
    archive_path = DATA_DIR / "raw" / "anythingpoi_turkey_v0.1.zip"
    adapter = AnythingPOITurkeyAdapter(archive_path)
    samples = adapter.sample_per_partition(
        sample_size=5,
        seed=42,
        columns=(),
    )

    # for partition, pois in samples.items():
    #     print(f"{partition}: {len(pois)} POIs")
    #     for poi in pois:
    #         print(f"  {poi.id}: {poi.name}")

    for partition, pois in samples.items():
        print(partition)
        print(pois[0])
        break


if __name__ == "__main__":
    main()
