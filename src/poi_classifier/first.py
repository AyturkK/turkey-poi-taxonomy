from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter

if __name__ == "__main__":
    adapter = AnythingPOITurkeyAdapter(r"D:\Datasets\anythingpoi_turkey_v0.1.zip")
    pois = adapter.load()

    print(len(pois))

    for poi in pois[40:50]:
        print(poi)