# ADR-0004: Verify a scoped lineage claim

Status: proposed · Date: 2026-12-08 · Supersedes: ADR-0003 (single-detector assumption only) · Related: ADR-0002, ADR-0003 · Record-shape clauses superseded by [ADR-0005](0005-assessment-record-envelope.md)

## Context and Problem Statement

ProvenanceBench scores one subject/reference pair and returns `related`, `unrelated`, or `abstain` ([README](../../provenancebench/README.md)). The product question is whether a `base_model` claim is true, proximate, typed, and complete. A pair verdict is symmetric and carries no relation or hop, so it cannot answer that question ([#49](https://github.com/RedHatResearch/aibom-security/issues/49)). The claim unit, its failure modes, and its record mapping are defined in [lineage-claim.md](../research/lineage-claim.md).

This uses ADR-0003's revisit clause: a smoke needs a surface `score()` cannot express. It supersedes only the single-detector assumption. The eight phases, the human gates, and the mirror rule stand ([ADR-0003](0003-smoke-workflow.md)).

## Decision Outcome

We make the verifier's unit a scoped lineage claim, keep `score()` as the label-blind pair primitive, and add a claim, edge, and chain surface to the benchmark.

Rounds are R1 hop-omission baseline, R2 relation-typing baseline, R3 attack round 0, and R4 defense round 0.

## Consequences

Good, because a verdict now names the hop, the transformation class, the missing intermediates, and the confidence; #49 becomes expressible instead of invisible.

Bad, because claim truth needs evaluator adjudication and chain reconstruction; many claims will end `inconclusive`, and the benchmark's review load grows with every typed or multi-hop row.

## Contract

Items 2–7 and 10 specified the prototype record shape. They are superseded by [ADR-0005](0005-assessment-record-envelope.md) and the [assessment-record specification](../records/assessment-record-v1.md). Items 1, 8 and 9 stand.

1. `score()` remains the pair primitive and stays label-blind. It receives ids, pinned revisions, and stack only ([detect.py](../../provenancebench/detect.py)); the harness passes exactly those and joins labels for review after the call ([eval.py](../../provenancebench/src/pbench/eval.py)).
2. Superseded by [ADR-0005](0005-assessment-record-envelope.md). A claim is evaluated as one `urn:aibom:edge:1` finding per asserted hop plus one `urn:aibom:lineage:1` decision per judged sub-claim.
3. Superseded by [ADR-0005](0005-assessment-record-envelope.md). Direction is fixed in the record, not inferred from the score. The edge `source` is the derived copy and `target` the ancestor; the inverse is derived by the reader. A positive ancestry decision requires an ordered edge; without one the outcome is `inconclusive`.
4. Superseded by [ADR-0005](0005-assessment-record-envelope.md). Proximity and completeness are separate sub-claims. A known omitted hop yields `inconclusive` on proximity, never `satisfied`; a `satisfied` chain has one edge per declared hop and resolving evidence for each.
5. Superseded by [ADR-0005](0005-assessment-record-envelope.md). Relation typing is decision-level. The edge uses the three-value enum; the decision relation is an open lowercase token. No relation is marked `satisfied` without a transformation witness in evidence.
6. Superseded by [ADR-0005](0005-assessment-record-envelope.md). Every satisfied decision names its transformation class and attack or utility grid. A calibration outside that domain is `out_of_domain`, and the decision is `inconclusive`; a result from R1 or R2 is not reused in R3 or R4 without re-scoring.
7. Superseded by [ADR-0005](0005-assessment-record-envelope.md). A decisive outcome requires `calibration.status: valid` with null and fit refs, plus resolving evidence. Missing calibration holds.
8. Existing `pairs.yaml` rows are never edited. The claim surface is a new append-only manifest that references pinned pair ids and adds `neg_mistag` and hop rows ([ADR-0002](0002-one-pair-registry.md), [pairs.yaml](../../provenancebench/pairs.yaml)).
9. Each round freezes its claim ids, metrics, thresholds, and attack budget in a pre-registration before the first scored run ([ADR-0003](0003-smoke-workflow.md), gate G2). No target number is set in this ADR.
10. Superseded by [ADR-0005](0005-assessment-record-envelope.md). A pair score does not make a hop `observed_transform`; a card hop is `reported`. A contradicted `neg_mistag` claim emits no edge and a `contradicted` existence decision ([lineage-claim.md](../research/lineage-claim.md)).

## Considered Options

- Keep pairwise relatedness and add a `mistag` label — rejected: a symmetric score cannot answer proximity, direction, or chain, so #49 would remain invisible.
- Treat the card `base_model` string as the label — rejected: the field has no revision and is the claim under test; using it as a label would make the detector label-aware and circular ([#45](https://github.com/RedHatResearch/aibom-security/issues/45), [#78](https://github.com/RedHatResearch/aibom-security/issues/78)).
- Build the graph and query layer first — rejected: the edge and decision records already define the target; a graph without verified hops stores assertions, not evidence.
- Scoped claim with edge and decision records — chosen.

## Revisit when

- `score()` gains a validated direction or relation output, which would let the edge carry more than a reported hop.
- R1 or R2 shows claim-level fields add no decision value over T1, or claim adjudication agreement falls below its pre-registered floor ([lineage-claim.md](../research/lineage-claim.md)).
- A standards body defines a normative verified-lineage field that the records should adopt instead of `urn:aibom:edge:1`.
