Run the Pangu case.

Goal doc: `.scratch/pangu/GOAL.md` in this repo. Read it fully before doing anything; it is self-contained (frozen witness pool, pre-registered thresholds and decision contract, DAG with wave schedule, hardware contract). Also read `.scratch/pangu/witness_vetting.md` and `.scratch/pangu/dag_parallelism.md` when the goal doc points to them.

Hard rules from the doc, restated: register the open questions (§10) before touching weights; adapter known-answer tests must pass before any subject score (§5); every threshold is anchor-relative, measured in-run; the σ-curve is demonstration-only and never enters the verdict; witnesses are frozen — post-hoc swaps are pre-registration violations (§7); artifacts go in a persistent content-addressed store, never /tmp; no `trust_remote_code` execution; serialize heavy nodes.

Deliverable per §9: verdict artifact (consistent-with-derivation / consistent-with-independence / inconclusive), calibration table with every number next to its anchor, artifact inventory. Post to issue #121; second-agent review before anything public.
