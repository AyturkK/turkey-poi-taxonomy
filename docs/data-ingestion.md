# Data ingestion design note

**Status:** design note; the source adapters are prototypes and this is not an
approved experiment protocol.

**Current scope:** per the project decision on 2026-11-07, detailed license
review is deferred and is not a blocker for research prototyping. Source license
and attribution information remains recorded for later review before any
redistribution or deployment decision.

## Purpose

Convert source-specific POI files into a consistent internal representation
without hiding source data, silently discarding records, or coupling ingestion
to concept discovery and taxonomy construction.

## Proposed boundaries

1. **Source adapter:** recognizes one declared source and version; inspects its
   schema and streams records or batches into the internal representation.
2. **Quality report:** records missing fields, invalid values, duplicates,
   coordinate/geometry issues, and jurisdiction checks as counts and reviewable
   examples. A finding is not an instruction to delete a record.
3. **Dataset manifest:** records source/version, retrieval date, file checksum,
   adapter version, license/attribution, schema mapping, and processing options.
4. **Research pipeline:** consumes the normalized dataset after intake. Candidate
   extraction and taxonomy methods remain independent of source-specific file
   formats.

The adapter boundary should support streaming. A method that requires every
record to be held in a Python list is not suitable as the default for the large
source examined below. A small in-memory convenience path may still be useful
for fixtures and exploratory notebooks.

## AnythingPOI Turkey v0.1: verified facts

- The Zenodo record describes 2,201,304 POIs and an archive of approximately
  1.6 GB.
- The archive contains GeoParquet files partitioned by Tier-1 category, plus
  PMTiles and coverage-statistics CSVs. The project page reports 18 GeoParquet
  files and 35 columns per file.
- The record specifies ODbL 1.0 and attribution to OpenStreetMap contributors
  and Overture Maps Foundation. It also states that derivative databases must
  be released under ODbL.

These are source-level claims. The inspection below checks them against the
archive now present in the workspace; it does not establish country-boundary
membership or explain discrepancies between the archive and its bundled
statistics.

## Inspection of the added archive

Inspected `data/raw/anythingpoi_turkey_v0.1.zip` without extracting or modifying
it. SHA-256:

```text
8693f69d0548f7e3712b68180cade13a2c61526c55ba13832a7dd859d85f0270
```

Observed facts:

- The archive has 18 Parquet category partitions, one README, a license, a
  citation file, two statistics CSVs, and one PMTiles file. The PMTiles file is
  about 1.30 GiB compressed; the Parquet files together are about 216 MiB
  compressed (263 MiB uncompressed). The archive need not be unpacked wholesale
  to inspect the Parquet data.
- The 18 Parquet files have the same 35-column Arrow schema and one row group
  each. The columns include source IDs, name, `tier1`/`tier2`, source labels,
  contact/attribute fields, confidence and match signals, plus a WKB `geometry`
  column. GeoParquet metadata declares point geometry in EPSG:4326.
- Summing the Parquet metadata and rows gives **2,198,474** records. The README
  and statistics CSVs claim **2,201,304**, a difference of **2,830**. In the
  Parquet rows, `sources` counts are 303,433 `osm`, 1,864,146 `overture`, and
  30,895 `osm,overture`; the published source statistics report 306,263,
  1,864,146, and 30,895 respectively. Thus the observed count discrepancy is
  entirely in the OSM-only total. The cause is not yet known.
- The inspected key fields (`id`, `name`, `tier1`, `tier2`, `sources`,
  `confidence_score`, and `geometry`) had no null or empty values in the row
  scan. Every inspected `id` begins with `at_`, although the bundled README
  describes source-specific ID prefixes. Preserve `sources`, `osm_id`, and
  `overture_id`; do not infer provenance from the `id` prefix.
- The README gives a coarse extent of `[25.4, 35.8, 44.8, 42.1]` (west, south,
  east, north). A scan found **4,919** coordinates outside that rectangle,
  including obvious records around Bulgaria and a broader outlier range in the
  Transportation partition. This is a candidate count from a rectangular
  extent, **not** a count of records outside Türkiye: the extent is not an
  administrative boundary and itself does not enclose all observed points.
  An exact jurisdiction report still needs a named, versioned boundary polygon
  and an explicit boundary predicate.

These inconsistencies should be surfaced in the intake report. They should not
be “fixed” by dropping rows or trusting the bundled counts without a documented
choice. The source `confidence_score` measures source conflation evidence; it
must not be treated as confidence in a newly inferred place type.

### `cuisine` field semantic audit

The archive README describes `cuisine` as cuisine types for food POIs and lists
`cuisine_match` as one of the conflation signals. A full projected scan of the
Parquet records found non-empty `cuisine` values across source groups as follows:

| `sources` value | Records | Non-empty `cuisine` |
| --- | ---: | ---: |
| `osm` | 303,433 | 6,198 |
| `overture` | 1,864,146 | 766,856 |
| `osm,overture` | 30,895 | 2,705 |

For Overture-only records, frequent values include `shopping` (28,143),
`restaurant` (26,084), `cafe` (22,961), `accommodation` (21,418), and `motel`
(17,965). Non-empty values also occur under all 18 `tier1` partitions, including
Accommodation, Healthcare, and Transportation. These values are category-like,
not cuisines in the ordinary sense. The archive does not document the exact
field-level provenance or transformation that produced these values, and the
`sources` label describes the POI record, not necessarily the source of each
attribute. Treat this column as source-mixed and potentially target-leaking
until its mapping is verified. The pilot's raw-column candidate list is a field
audit only; it is not a valid input condition for the main taxonomy experiment.

## Pilot sampling implications

The data are already partitioned by the source's `tier1` labels, and each
partition is a single row group. Reading only the first N rows is easy but may
depend on source ordering. A pilot should use a fixed, recorded sample selected
within each partition, with the same POI IDs reused across method comparisons.
Equal counts per partition are useful for comparing categories; a sample
proportional to partition size is more suitable for an overall-distribution
estimate. These are different experimental questions and should be named as
separate sampling modes. Source `tier1`/`tier2` labels should be kept out of
text-only discovery inputs when measuring independent concept discovery.

For a first boundary-check baseline, HGM's **Türkiye Mülki İdare Sınırları**
product is a possible polygon source: HGM distributes it as ESRI Shapefile, free
for non-commercial use with HGM attribution. HGM also explicitly says the
boundaries are indicative, derived from different sources, and that neither the
map nor data derived from it is official. This makes it a documented research
check, not legal ground truth. Its use conditions also need revisiting before
any commercial deployment or redistribution; that review is deferred under the
current project scope. Record the exact downloaded file,
date, checksum, CRS, country-layer selection, and point-in-polygon rule.

## Reader implementation status

`AnythingPOITurkeyAdapter.iter_pois()` now streams all direct
`data/*.parquet` members in batches, retaining source IDs, source categories,
attributes, source labels, and geometry WKB. `sample_per_partition()` implements
fixed-seed reservoir sampling over each category partition, so it does not
select only the first rows. The per-partition sample is intentionally balanced;
it does not represent the full category distribution. Keep the archive SHA-256,
seed, partition names, sample size, and selected POI IDs with each experiment.
Both reader methods can project optional columns while always retaining `id`
and `name`; use this for experiments that do not need every attribute or the
geometry payload. Sampling still scans every row in the selected Parquet files;
projection reduces decoded fields and retained payload, but its runtime impact
on the ZIP-compressed archive has not yet been measured.
`load()` remains a convenience for small fixtures and should not be used for
the full archive.

## Implementation constraints

- Keep original files immutable; write normalized outputs and reports to
  separate locations.
- Preserve source identifiers, source categories, and relevant attributes.
- Do not silently drop records that fail a quality or boundary check; report a
  status and reason so later experiments can choose an explicit policy.
- Treat the jurisdiction check as a separate validation step. Record the
  boundary dataset/version, coordinate reference system, and spatial predicate
  once these are selected.
- Keep file parsing and field mapping in the adapter. Keep generic quality
  checks and research methods outside it.
- Record enough run metadata to reproduce a conversion and compare adapter or
  validation choices.

## Remaining validation work

- Reconcile the 2,830-record discrepancy between Parquet partitions and bundled
  statistics; do not silently adjust either count.
- Compare all points to a selected, versioned boundary geometry. Report
  boundary-check outcomes and a near-boundary uncertainty rule separately.
- Inspect value distributions and representative records by source/category;
  non-null fields alone do not establish semantic correctness.
- Decide which source fields are allowed into each experiment. In particular,
  keep provider `tier1`/`tier2` out of text-only discovery conditions.
- Persist an experiment manifest and the exact sampled POI IDs so method
  comparisons reuse the same records.

## References

- [AnythingPOI Turkey v0.1, Zenodo record](https://doi.org/10.5281/zenodo.20013733)
- [AnythingPOI project description](https://jameswil.com/work/anythingpoi/)
- [geoBoundaries API documentation](https://www.geoboundaries.org/api.html)
- [HGM Türkiye Mülki İdare Sınırları product and use conditions](https://www.harita.gov.tr/urun/turkiye-mulki-idare-sinirlari/232)
