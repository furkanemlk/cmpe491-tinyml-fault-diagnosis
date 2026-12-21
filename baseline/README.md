# Baseline: reimplementation of Asutkar et al. (2023)

This folder reimplements the CNN and the five transfer strategies of Asutkar et al., *Expert Systems with Applications* 213, 119016 (2023), and audits how far the published CWRU→IMS results can be reproduced from the public data.

The local baseline used in the final report comes from `sampling_audit.py` (condition `de20k_all`, random target sampling): Conv W+B 98.89 ± 0.79%, Conv bias 82.00 ± 7.10%, Dense bias 73.28 ± 3.70%. Dense W+B and the no-adaptation model stay below the published values. The published 1600 source windows per class of 20000 points cannot be produced from the official 1797 rpm healthy recording, so none of these runs is an exact replication of Table 5.

| File | Purpose |
|---|---|
| `accuracy_level_conv_refinement.py` | Give Conv W+B the same validation search budget as the Dense study. |
| `accuracy_level_study.py` | Validation-selected numerical accuracy study, NOT exact paper replication. |
| `author_protocol_audit.py` | Independent diagnostic of author-associated public scripts, not an exact replication. |
| `dense_protocol_audit.py` | Dense/no-transfer protocol sensitivity, never recovery by accuracy matching. |
| `framework_audit.py` | Paired, fixed-schedule loss/optimizer audit. No accuracy-based stopping. |
| `keras_compatibility.py` | Explicit Keras training semantics, kept separate from historical CE runs. |
| `overlap_diagnostic.py` | Explicitly NON-paper diagnostic:1600 distinct overlapping source windows/class. |
| `paper_baseline.py` | CMPE491 — Baseline: Asutkar et al. (2023), ESWA 213, 119016. |
| `reproduce.py` | Auditable reimplementation of Asutkar et al., Sections 2.3 and 3.1–3.3. |
| `sampling_audit.py` | Sampling sensitivity, never an inverse recovery of the authors' manifest. |
| `search_validation.py` | Predeclared validation-only sensitivity search, followed by frozen evaluation. |
| `source_budget_audit.py` | Separate diagnostic: source optimizer update count, not paper epoch replication. |
| `tensorflow_audit.py` | Actual TensorFlow check of mapped weights, losses, gradients and Adam. |
| `verify_accuracy_level_search.py` | Reload every validation-search model; never access target TEST features. |
| `verify_framework_audit.py` | Independent checkpoint and split verification for framework_audit.py. |
| `verify_source_budget.py` | Verify every source-budget checkpoint and the repeated100-epoch control. |
