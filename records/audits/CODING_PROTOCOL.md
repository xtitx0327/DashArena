# Failure Audit Coding Protocol

Each record must be judged from the task document, the initial and page screenshots, the interaction trajectory, its execution report, and the generated HTML when needed. Automated signatures and sampling strata are retrieval metadata, not ground-truth labels.

## Primary cause

Choose exactly one broad, stage-based label.

- `construction_runtime`: the artifact cannot initialize or remain in a usable rendered state because of malformed code, loading deadlock, or runtime exceptions.
- `data_grounding`: the dashboard loads but binds, parses, aggregates, or derives source data incorrectly, including undefined, NaN, implausible, or fabricated values.
- `analytical_fulfillment`: the main requested analytical questions, components, comparisons, or pages are materially omitted or only superficially implemented.
- `interaction_fulfillment`: controls or chart actions are absent, unreachable, invalid, unwired, or fail to propagate meaningful state changes.
- `presentation_readability`: the main defect is an inappropriate encoding, clipping, overlap, illegible density, weak hierarchy, or misleading visual presentation.
- `environment_dependency`: the observed failure mainly depends on an external CDN, browser policy, or infrastructure condition rather than a self-contained implementation defect.
- `evaluator_uncertain`: available evidence is insufficient or instrumentation conflicts with visible behavior.
- `no_material_failure`: no material defect is supported by the inspected evidence.

Choose the earliest root cause that explains downstream symptoms. For example, if a syntax error prevents every interaction, use `construction_runtime`, not `interaction_fulfillment`.
Unavailable externally hosted map geometry or map scripts are coded as `construction_runtime`, because the delivered artifact is responsible for resolving the resources required by its own views.

## Secondary symptoms

Choose zero or more concise labels from this vocabulary:

`syntax_error`, `loading_deadlock`, `runtime_exception`, `external_resource`, `data_request`, `schema_mismatch`, `undefined_or_nan`, `incorrect_aggregation`, `fabricated_value`, `missing_component`, `missing_page`, `shallow_analysis`, `invalid_target`, `invalid_control_value`, `blocked_action`, `unwired_control`, `no_cross_view_update`, `trajectory_overclaim`, `clipping_or_overlap`, `illegible_density`, `poor_encoding`, `weak_hierarchy`, `empty_view`, `instrumentation_gap`.

## Attribution

- `model`: evidence supports a generated-artifact or self-authored-trajectory defect.
- `environment`: the result depends primarily on external execution conditions.
- `evaluator`: the checker or available evidence is likely responsible.
- `none`: no material failure.

## Required record

```json
{
  "sample_id": "fa001",
  "case_id": "...",
  "model": "...",
  "primary_cause": "interaction_fulfillment",
  "secondary_symptoms": ["invalid_target", "trajectory_overclaim"],
  "attribution": "model",
  "material_failure": true,
  "severity": "major",
  "evidence": "One or two factual sentences tied to visible or logged evidence.",
  "task_coverage_note": "One concise sentence about requested analytical coverage.",
  "interaction_note": "One concise sentence about trajectory execution and visible changes.",
  "visual_note": "One concise sentence about readability and encoding."
}
```

`severity` is one of `none`, `minor`, `major`, or `catastrophic`. Do not infer correctness solely from the sampling stratum or Judge language. An execution-clean control may contain a real semantic or visual defect, and a signal-enriched candidate may reflect an evaluator targeting error rather than an artifact defect.
