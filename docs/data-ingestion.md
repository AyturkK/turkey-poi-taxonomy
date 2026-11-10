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

1. **Source connector:** acquires source records from a local file, API, or web
   page. API and scraping concerns such as pagination, retries, and response
   capture belong here, not in taxonomy methods.
2. **Raw capture:** stores each retrieved source snapshot unchanged with its
   retrieval/run metadata. Reprocessing should not require refetching a mutable
   endpoint or repeating a scrape.
3. **Source adapter:** recognizes one declared source and version; inspects its
   schema and maps records or batches into the internal representation.
4. **Quality report:** records missing fields, invalid values, duplicates,
   coordinate/geometry issues, and jurisdiction checks as counts and reviewable
   examples. A finding is not an instruction to delete a record.
5. **Dataset manifest:** records source/version, retrieval date, file checksum,
   connector and adapter versions, field mappings, and processing options.
6. **Research pipeline:** consumes normalized records after intake. Candidate
   extraction and taxonomy methods remain independent of source-specific APIs,
   scraping, and file formats.

The target system is expected to receive POIs from multiple independent sources,
including APIs and web scraping, rather than depending on one provider. Keep
source-specific acquisition and schema mapping behind separate connectors and
adapters so a source can be added without changing candidate or hierarchy
methods.

Preserve provenance at the **field-value level**, not only as a record-level
source list. A conflated POI may have its name from one source, a category from
another, and a phone number from a third. Store the original value and its
source alongside any chosen normalized value; otherwise fields with identical
names (such as the audited AnythingPOI `cuisine` column) can silently combine
different meanings. Cross-source entity matching and value selection are
separate, reviewable steps; neither should overwrite the raw captures.

### Flexible attributes and temporal history

Keep the shared POI core small and stable (identity, name, geometry, and source
links). Source- or POI-type-specific facts should be representable as named
attribute observations rather than requiring a new core field for every type.
An observation should retain at least the attribute key, raw value, normalized
value when available, source, and retrieval/recorded time. Units and language
may be attached when relevant. Attribute availability alone does not make an
attribute a feature for taxonomy induction; experiment configurations decide
which attribute groups are used.

Do not overwrite a changed value. Keep successive observations so the current
view can be rebuilt and prior evidence remains inspectable. Where supported,
distinguish **valid time** (when the value applied in the real world) from
**recorded time** (when the system learned or stored it). A source's retrieval
date establishes recorded time, not necessarily when a real-world change took
effect. Leave valid-time boundaries unknown unless evidence supports them.
This follows the established temporal-database distinction between valid and
transaction time ([Clifford & Isakowitz, 1992](https://archive.nyu.edu/jspui/handle/2451/14356?mode=full)).

For example, if evidence says a venue was named “Bakkal Hüseyin” in 2011 and
“Hüseyin Big Shop” in 2013, preserve both name observations and their sources.
If the evidence only shows the two values at those dates, do not claim an exact
change date between them. The current-name view can select the latest supported
value while the history remains available. This temporal design applies to
attributes that change; immutable source snapshots and ingestion runs also keep
their own capture times.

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

`POI.attribute_observations` represents sourced value assertions with the
canonical attribute key, raw source value, optional normalized value, source
record/field, evidence URI, recorded time, and real-world valid-time bounds.
Treat assertions as append-only; a changed value adds another observation. The
AnythingPOI adapter currently keeps its source snapshot values in the existing
`attributes` mapping and does not duplicate them as observations. That archive
does not establish upstream provenance for each field, and reading it does not
provide a reliable ingestion timestamp. This prototype therefore does not yet
persist historical revisions; those require an ingestion-run and observation
store rather than fabricated timestamps during a read.

For an API or scraper, the intake connector should create observations from
the fields and evidence it actually receives, including the endpoint/page URI
and source record or field name when available. Set `recorded_at` to the time
the system captured the evidence. Set `valid_from`/`valid_to` only when the
source supports those real-world dates. For example, a page fetched today
stating a venue's current name establishes what the page said today; it does
not establish when that name first became valid. Keep prior observations when
the next capture reports another value. Expose a current-value view only after
a field-specific source-selection rule is defined; latest capture time alone
does not prove which claim is currently true.

`build_attribute_observations()` in `poi_classifier.data.attribute_mapping`
implements the source-field mapping step. Each adapter provides an explicit
canonical-key-to-source-field mapping, an aware capture timestamp, and any
normalizers it chooses. The helper skips absent/null fields, keeps raw values,
and stores normalized values separately. It does not infer valid-time dates or
select the preferred value across sources.

`ingest_attribute_record()` composes mapping with an `ObservationStore` and
returns the observations it appended. The store is passed through a protocol,
so a source connector can use the JSONL implementation now and a database
implementation later without changing field mapping.

The first persistence implementation is `JsonlObservationStore` in
`poi_classifier.data.observation_store`. It appends one JSONL row per
observation, including a schema version, POI ID, optional ingestion run ID, and
the assertion. `iter_observations()` streams records back and can filter by POI
ID or attribute key without loading the full history. The caller supplies
timestamps; storage does not invent them.
This is a single-process research prototype: it does not deduplicate retries,
coordinate concurrent writers, or choose a current value. Use JSON-compatible
attribute values. A database-backed store can later implement the same
append/read boundary if ingestion volume or concurrent workers require it.

`RawCaptureStore` in `poi_classifier.data.raw_capture` stores exact response
bytes under a SHA-256 content path and appends a JSONL capture manifest with
the source URI, retrieval time, content type, connector version, and run/record
IDs. Repeated identical bodies reuse the blob but still receive separate
manifest entries. Store captures under an ignored path such as
`data/raw/acquisitions/`; adapters can then parse these saved bytes, making
normalization reproducible without refetching a changing API or webpage.
Reading a capture verifies its checksum. This is still a local single-process
prototype; it does not provide coordinated concurrent writes or remote backup.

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
