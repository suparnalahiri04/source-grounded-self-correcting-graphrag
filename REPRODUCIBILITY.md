
# Research Reproducibility Guide

## 1. Research Manuscript

**Title:** Source-Grounded Self-Correcting GraphRAG for Reliable Multi-Hop Question Answering

**Year:** 2026

This document describes the experimental environment, datasets,
evaluation procedures, recorded results, and reproducibility
limitations associated with the research manuscript.

## 2. Experimental Environment

The recorded local experimental environment includes:

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python | 3.14.11 |
| Processor | Intel Core i7-1165G7 |
| CPU cores | 4 physical cores, 8 logical processors |
| System memory | Approximately 16 GB |
| Graphics | Intel Iris Xe Graphics |
| Groq SDK | 1.7.0 |
| NumPy | 2.5.5 |
| Python-dotenv | 1.2.4 |
| Matplotlib | 3.11.2 |

The complete installed Python environment is recorded in
requirements-lock.txt.

The hosted language models execute remotely through the API.
Local hardware specifications do not describe the provider's
inference infrastructure.

## 3. Language Models

The recorded enterprise experiments use:

- Generator: qwen/qwen3.8-27b
- Runtime verifier: qwen/qwen3.8-27b
- External evaluator: openai/gpt-oss-120b
- Generation temperature: 0

The external evaluator is a separate language model from the
generation and runtime verification model.

External evaluation is model-based and does not constitute
independent human validation.

## 4. Experimental Configuration

| Parameter | Value |
|---|---|
| Initial text retrieval depth | 3 |
| TF-IDF hybrid weight | 0.60 |
| BM25 hybrid weight | 0.40 |
| Maximum graph traversal depth | 2 hops |
| Initial graph triplet budget | 12 |
| Maximum correction retries | 2 |
| Maximum targeted claim queries | 3 |
| Supplementary text-chunk budget per retry | 2 |
| Supplementary graph-triplet budget per retry | 4 |
| Strict verification release threshold | 1.0 |
| Statistical resampling seed | 42 |
| Bootstrap resamples | 10,000 |

These settings describe the reported experimental framework.
Individual baseline configurations differ in their use of graph
retrieval, verification, and correction.

## 5. Synthetic Enterprise Benchmark

The enterprise benchmark contains 30 synthetic source records
and 50 questions.

### Question Distribution

| Category | Questions |
|---|---:|
| Single-hop | 10 |
| Two-hop | 15 |
| Three-hop | 10 |
| Unanswerable | 10 |
| Misleading premise | 5 |
| Total | 50 |

Dataset files:

- data/benchmark/corpus/enterprise_corpus.json
- data/benchmark/questions/enterprise_questions.json

Six experimental configurations are evaluated:

- M1: TF-IDF Vector RAG
- M2: Hybrid RAG
- M3: GraphRAG
- M4: Self-Correcting Hybrid RAG
- M5: Self-Correcting GraphRAG
- M6: Source-Grounded Self-Correcting GraphRAG

The enterprise evaluation comprises 300 experimental runs.

## 6. Recorded Experimental Outputs

### Baseline Experiments

Directory:

    outputs/benchmark/

Principal files:

- enterprise_results.json
- enterprise_results.csv
- enterprise_summary.csv

### Proposed M6 Framework

Directory:

    outputs/grounded_benchmark/

Principal files:

- m6_0217ffb1061b_results.json
- m6_0217ffb1061b_results.csv
- m6_0217ffb1061b_evaluation.json
- m6_0217ffb1061b_summary.json

### External Evaluation

Directory:

    outputs/independent_evaluation/

Principal files:

- full_b4eb64adf0555a35.json
- full_b4eb64adf0555a35_summary.csv
- calibration_v1.json

### Statistical Analysis

Directory:

    outputs/statistical_analysis/

Principal files:

- descriptive_statistics.csv
- paired_comparisons.csv
- abstention_analysis.csv
- category_analysis.csv
- failure_analysis.csv
- statistical_report.json
- stress_analysis.csv

### Component Analysis

Directory:

    outputs/component_analysis/

Principal files:

- component_details.csv
- component_summary.csv
- component_report.json

### Public Retrieval Evaluation

Directory:

    outputs/public_retrieval_only/e1341cdfe473aa86/

Principal files:

- retrieval_results.csv
- retrieval_summary.csv
- category_summary.csv
- retrieval_report.json

### Structural Robustness

Directory:

    outputs/robustness/

Principal file:

- test_results.txt

## 7. Reproduction Without Paid API Calls

The recorded results allow researchers to inspect the
reported experimental findings without generating new
language model responses.

The offline reproduction workflow includes:

1. Inspect the synthetic benchmark.
2. Inspect recorded baseline and M6 responses.
3. Inspect external evaluation scores.
4. Recalculate descriptive statistics.
5. Recalculate paired statistical comparisons.
6. Inspect component-level evidence recovery.
7. Inspect public retrieval summaries.
8. Examine recorded structural robustness outcomes.

The principal statistical analysis module is:

    experiments/statistical_analysis.py

Inspect the available command-line options:

    python -m experiments.statistical_analysis --help

The component analysis implementation is:

    experiments/ablation_analysis.py

The component analysis is observational and should not
be interpreted as a controlled causal ablation.

Preserve the original recorded outputs before regenerating
any result files.

## 8. Live Experimental Reproduction

Live generation and external evaluation require a valid
Groq API key and access to the recorded model identifiers.

Principal experimental modules:

    experiments/run_benchmark.py
    experiments/run_grounded_benchmark.py
    experiments/independent_evaluation.py
    experiments/stress_test.py

Review the configuration and command-line options of
each module before execution.

Live experiments may incur API charges and are subject
to provider rate limits.

Do not overwrite the original experimental results.

Hosted model updates and nondeterministic inference
may prevent exact numerical reproduction.

## 9. Public MultiHop-RAG Retrieval Evaluation

The supplementary public retrieval evaluation uses
100 sampled MultiHop-RAG questions.

### Sampling Configuration

| Category | Questions |
|---|---:|
| Comparison | 33 |
| Inference | 32 |
| Temporal | 23 |
| Null | 12 |
| Total | 100 |

Sampling seed: 42

### Retrieval Configuration

- Text chunk size: 400 words
- Chunk overlap: 80 words
- Prepared text chunks: 3,455
- Retrieval methods: TF-IDF, BM25, Hybrid
- Retrieval depths: 3, 5, 10, 20

Total retrieval evaluations: 1,200.

Evidence-recall summaries are calculated over the 88
answerable questions.

Third-party source data are not redistributed in this
repository pending licensing verification.

Obtain the original dataset from its authorized source
before running dataset preparation.

Relevant implementation files:

    prepare_public_benchmark.py
    experiments/public_dataset.py
    experiments/public_metrics.py
    experiments/public_retrieval.py
    experiments/run_public_retrieval_only.py

The reported public benchmark evaluation is retrieval-only.
It does not establish end-to-end M6 performance on
the public benchmark.

## 10. Statistical Evaluation

The statistical analysis includes:

- Macro-averaged faithfulness.
- Macro-averaged citation accuracy.
- Answer coverage.
- Overall success.
- Strict success.
- Grounded-cited success.
- Paired bootstrap confidence intervals.
- Exact McNemar tests for binary outcomes.
- Holm multiple-comparison adjustment.

Bootstrap resampling uses 10,000 resamples with seed 42.

Reported binary success improvements are descriptive
and do not establish statistically significant superiority
in the paired comparisons.

## 11. Structural Robustness Testing

The recorded structural robustness evaluation contains
30 deterministic tests.

| Outcome | Count |
|---|---:|
| Passed | 24 |
| Failed | 5 |
| Errors | 1 |
| Total | 30 |

The known unresolved cases concern:

- Mixed valid and malformed citations.
- Duplicate graph triplets.
- Duplicate initial evidence chunks.
- Semantic relation entailment.
- Null evidence handling.
- Empty mocked verification audits.

These outcomes are retained rather than removed or
silently corrected.

The evaluated implementation should remain unchanged
when reproducing the reported experiments.

## 12. Principal Reported Results

| Metric | M5 | M6 |
|---|---:|---:|
| External faithfulness (%) | 92.16 | 99.05 |
| Citation accuracy (%) | 91.18 | 96.19 |
| Overall success (%) | 88 | 90 |
| Strict success (%) | 80 | 88 |
| Answer coverage (%) | 68 | 70 |

The proposed framework increases the mean retrieved
text-chunk budget by 12.58% relative to M5.

These results describe the recorded synthetic enterprise
benchmark and should not be interpreted as universal
performance guarantees.

## 13. Reproducibility Limitations

- Synthetic benchmark size and domain coverage.
- Development-set selection effects.
- Hosted language model availability.
- Nondeterministic model behavior.
- API rate limits and provider charges.
- Model-based external assessment.
- Conservative abstention.
- Incomplete citation chains.
- Unresolved structural robustness cases.
- Observational component comparisons.
- Retrieval-only public benchmark evaluation.

## 14. Research Integrity

The repository preserves the evaluated implementation
and recorded experimental results.

Known failures and limitations are documented explicitly.

Future modifications should be maintained separately
from the implementation associated with the reported
research results.
