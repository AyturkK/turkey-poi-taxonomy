"""Composable academic taxonomy induction pipelines and experiment runner."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from poi_classifier.candidate_extraction.base import CandidateExtractor
from poi_classifier.candidate_extraction.composite import CandidateFilter
from poi_classifier.evaluation import (
    TaxonomyEvaluation,
    TaxonomyStructureMetrics,
    evaluate_taxonomy,
    summarize_taxonomy_structure,
)
from poi_classifier.models import POI, TermCandidate
from poi_classifier.taxonomy import (
    DirectTaxonomyInducer,
    Taxonomy,
    TaxonomyExpander,
    TaxonomyInducer,
)

PipelineParadigm = Literal["staged_inducer", "staged_expander", "direct_inducer"]


@dataclass(frozen=True)
class TaxonomyPipelineResult:
    """Output and evaluation bundle produced by one taxonomy pipeline run."""

    pipeline_name: str
    paradigm: PipelineParadigm
    taxonomy: Taxonomy
    structure_metrics: TaxonomyStructureMetrics
    candidates: tuple[TermCandidate, ...] = ()
    evaluation: TaxonomyEvaluation | None = None


class TaxonomyPipeline(Protocol):
    """Shared contract for end-to-end taxonomy generation pipelines."""

    name: str

    def run(
        self,
        pois: Sequence[POI],
        *,
        reference: Taxonomy | None = None,
    ) -> TaxonomyPipelineResult: ...


class StagedTaxonomyPipeline:
    """Term-centric pipeline: extract candidates -> filter -> induce or expand."""

    def __init__(
        self,
        *,
        name: str,
        extractor: CandidateExtractor,
        inducer: TaxonomyInducer | None = None,
        expander: TaxonomyExpander | None = None,
        seed: Taxonomy | None = None,
        candidate_filter: CandidateFilter | None = None,
    ) -> None:
        if not name.strip():
            raise ValueError("Pipeline name must not be empty.")
        has_inducer = inducer is not None
        has_expander = expander is not None or seed is not None
        if has_inducer and has_expander:
            raise ValueError(
                "Configure either 'inducer' or ('expander' and 'seed'), not both."
            )
        if not has_inducer and (expander is None or seed is None):
            raise ValueError(
                "Configure either 'inducer' or both 'expander' and 'seed'."
            )

        self.name = name
        self.extractor = extractor
        self.inducer = inducer
        self.expander = expander
        self.seed = seed
        self.candidate_filter = candidate_filter

    def run(
        self,
        pois: Sequence[POI],
        *,
        reference: Taxonomy | None = None,
    ) -> TaxonomyPipelineResult:
        candidates = self.extractor.extract(pois)
        if self.candidate_filter is not None:
            candidates = self.candidate_filter.filter(candidates, pois)

        if self.inducer is not None:
            paradigm: PipelineParadigm = "staged_inducer"
            taxonomy = self.inducer.induce(candidates)
        else:
            assert self.expander is not None and self.seed is not None
            paradigm = "staged_expander"
            taxonomy = self.expander.expand(self.seed, candidates)

        return _finalize_result(
            pipeline_name=self.name,
            paradigm=paradigm,
            taxonomy=taxonomy,
            pois=pois,
            candidates=tuple(candidates),
            reference=reference,
        )


class DirectTaxonomyPipeline:
    """Concept-extraction-free pipeline operating directly on POI records."""

    def __init__(
        self,
        *,
        name: str,
        inducer: DirectTaxonomyInducer,
    ) -> None:
        if not name.strip():
            raise ValueError("Pipeline name must not be empty.")
        self.name = name
        self.inducer = inducer

    def run(
        self,
        pois: Sequence[POI],
        *,
        reference: Taxonomy | None = None,
    ) -> TaxonomyPipelineResult:
        taxonomy = self.inducer.induce_from_pois(pois)
        return _finalize_result(
            pipeline_name=self.name,
            paradigm="direct_inducer",
            taxonomy=taxonomy,
            pois=pois,
            candidates=(),
            reference=reference,
        )


def compare_pipelines(
    pipelines: Sequence[TaxonomyPipeline],
    pois: Sequence[POI],
    *,
    reference: Taxonomy | None = None,
) -> list[TaxonomyPipelineResult]:
    """Run multiple pipelines on the exact same POI sample for comparison."""

    if not pipelines:
        raise ValueError("compare_pipelines requires at least one pipeline.")

    return [pipeline.run(pois, reference=reference) for pipeline in pipelines]


def _finalize_result(
    *,
    pipeline_name: str,
    paradigm: PipelineParadigm,
    taxonomy: Taxonomy,
    pois: Sequence[POI],
    candidates: tuple[TermCandidate, ...],
    reference: Taxonomy | None,
) -> TaxonomyPipelineResult:
    poi_ids = {poi.id for poi in pois}
    structure_metrics = summarize_taxonomy_structure(taxonomy, poi_ids=poi_ids)
    evaluation = (
        evaluate_taxonomy(taxonomy, reference, poi_ids=poi_ids)
        if reference is not None
        else None
    )
    return TaxonomyPipelineResult(
        pipeline_name=pipeline_name,
        paradigm=paradigm,
        taxonomy=taxonomy,
        structure_metrics=structure_metrics,
        candidates=candidates,
        evaluation=evaluation,
    )
