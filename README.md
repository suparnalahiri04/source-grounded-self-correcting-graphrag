
# Source-Grounded Self-Correcting GraphRAG

### Reliable Multi-Hop Question Answering through Source-Level Verification

![Python](https://img.shields.io/badge/Python-3.14.11-blue)
![Framework](https://img.shields.io/badge/Framework-GraphRAG-green)
![Evaluation](https://img.shields.io/badge/Evaluation-300%20Enterprise%20Runs-orange)
![Research](https://img.shields.io/badge/Research-Reproducibility-purple)

## Overview

This repository accompanies the research manuscript:

**Source-Grounded Self-Correcting GraphRAG for Reliable Multi-Hop Question Answering**

The proposed framework addresses unsupported claims, incomplete evidence chains, and unreliable citations in retrieval-augmented generation (RAG).

It integrates hybrid lexical retrieval, bounded knowledge graph traversal, original-source recovery, claim-level verification, targeted evidence expansion, and conservative answer abstention.

The central design principle is to separate graph-based evidence discovery from original-source verification. Graph relationships guide retrieval, while original textual evidence provides the basis for validating generated answers.

## Authors

- Suparna Lahiri — Corresponding Author
- Swastha Gupta
- Srishti Singh
- Thanvi Jeyashankar
- Shailesh D. Kamble

Department of Artificial Intelligence and Data Sciences  
Indira Gandhi Delhi Technical University for Women  
New Delhi, India

## Key Contributions

- Hybrid TF-IDF and BM25 retrieval.
- Bounded multi-hop knowledge graph traversal.
- Recovery of original textual evidence from graph relationships.
- Claim-level source-grounded verification.
- Targeted evidence expansion and bounded self-correction.
- Conservative answer release and abstention.
- External LLM-based assessment.
- Statistical, component-level, and structural robustness analysis.

## Framework Architecture
![Source-Grounded Self-Correcting GraphRAG Architecture](outputs/figures_final_v2/architecture.pdf)

[View the framework architecture (PDF)](outputs/figures_final_v2/architecture.pdf)

The framework follows the following conceptual workflow:

1. User question.
2. Hybrid lexical retrieval.
3. Bounded graph traversal.
4. Original-source recovery.
5. Evidence-grounded answer generation.
6. Claim-level verification.
7. Targeted evidence expansion when required.
8. Bounded answer regeneration.
9. Verified answer release or abstention.

## Experimental Configurations

| Method | Configuration |
|--------|---------------|
| M1 | TF-IDF Vector RAG |
| M2 | Hybrid RAG |
| M3 | GraphRAG |
| M4 | Self-Correcting Hybrid RAG |
| M5 | Self-Correcting GraphRAG |
| M6 | Source-Grounded Self-Correcting GraphRAG |

M6 represents the proposed framework.

## Experimental Results

The synthetic enterprise benchmark contains 50 questions and 30 source records, evaluated across six configurations, resulting in 300 experimental runs.

### External Evaluation

| Method | Faithfulness (%) | Citation Accuracy (%) | Overall Success (%) | Strict Success (%) | Coverage (%) |
|--------|-----------------:|----------------------:|--------------------:|-------------------:|-------------:|
| M1 | 98.96 | 93.75 | 84 | 82 | 64 |
| M2 | 97.31 | 90.32 | 80 | 78 | 62 |
| M3 | 92.38 | 84.29 | 90 | 82 | 70 |
| M4 | 98.89 | 96.67 | 80 | 78 | 60 |
| M5 | 92.16 | 91.18 | 88 | 80 | 68 |
| M6 | 99.05 | 96.19 | 90 | 88 | 70 |

Faithfulness and citation accuracy are macro-averaged over applicable released answers.

Overall and strict success are evaluated across all 50 questions per configuration, including appropriate abstentions.

### M6 versus M5

- Faithfulness improvement: 6.89 percentage points.
- Citation accuracy improvement: 5.01 percentage points.
- Strict success improvement: 8 percentage points.
- Overall success improvement: 2 percentage points.
- Mean retrieved text-chunk budget increase: 12.58%.

These results are descriptive. Paired statistical comparisons do not establish statistically significant superiority in binary success metrics.

## Supplementary Evaluation

### Stress Testing

The stress evaluation examines the detection and correction of deliberately injected unsupported claims.

It compares:

- S1: No correction.
- S2: Same-evidence correction.
- S3: Targeted evidence expansion.

The evaluation contains 30 runs across 10 questions.

### Public Benchmark Retrieval Evaluation

Retrieval-only experiments use 100 sampled questions from the MultiHop-RAG benchmark.

The evaluation compares TF-IDF, BM25, and hybrid retrieval at retrieval depths of 3, 5, 10, and 20, producing 1,200 retrieval evaluations.

This experiment evaluates retrieval effectiveness rather than end-to-end M6 answer generation.

### Component Analysis

Recorded experimental outputs are analyzed to characterize source recovery, evidence availability, retrieval overhead, and correction behavior.

This is an observational component analysis rather than a controlled causal ablation study.

### Structural Robustness

The evaluated implementation is examined using 30 deterministic robustness tests.

- Passed: 24
- Failed: 5
- Errors: 1

Known failures are retained for transparency and future development.

## Repository Structure

    source-grounded-self-correcting-graphrag/
    |
    |-- src/
    |   |-- pipeline.py
    |   |-- evaluate.py
    |
    |-- experiments/
    |   |-- source_grounded.py
    |   |-- method_config.py
    |   |-- experiment_runner.py
    |   |-- retrieval_adapter.py
    |   |-- run_benchmark.py
    |   |-- run_grounded_benchmark.py
    |   |-- independent_evaluation.py
    |   |-- statistical_analysis.py
    |   |-- ablation_analysis.py
    |   |-- stress_test.py
    |   |-- public_dataset.py
    |   |-- public_retrieval.py
    |   |-- public_metrics.py
    |   |-- run_public_retrieval_only.py
    |   |-- test_source_grounded.py
    |   |-- test_grounding_robustness.py
    |
    |-- data/
    |   |-- benchmark/
    |       |-- corpus/
    |       |-- questions/
    |
    |-- outputs/
    |   |-- benchmark/
    |   |-- grounded_benchmark/
    |   |-- independent_evaluation/
    |   |-- statistical_analysis/
    |   |-- component_analysis/
    |   |-- public_retrieval_only/
    |   |-- robustness/
    |
    |-- app.py
    |-- requirements.txt
    |-- requirements-lock.txt
    |-- .env.example
    |-- .gitignore
    |-- README.md

The structure above highlights the principal research files.

## Installation

The recorded experimental environment uses Python 3.14.11 on Windows.

Clone the repository:

    git clone https://github.com/suparnalahiri04/source-grounded-self-correcting-graphrag.git

    cd source-grounded-self-correcting-graphrag

Create a virtual environment:

    python -m venv .venv

Activate it using Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Install the project dependencies:

    python -m pip install -r requirements.txt

The requirements-lock.txt file records the complete installed experimental environment.

## API Configuration

Create a local environment configuration:

    Copy-Item .env.example .env

Replace the placeholder with your own Groq API key.

Never commit the actual .env file.

The recorded enterprise experiments use:

- Generation and runtime verification: qwen/qwen3.8-27b
- External evaluation: openai/gpt-oss-120b

Live API execution is subject to model availability, rate limits, and provider charges.

## Reproducibility

The project is organized to support:

1. Inspection of the evaluated implementation.
2. Examination of synthetic benchmark records.
3. Analysis of recorded experimental outputs.
4. Recalculation of statistical summaries.
5. Deterministic structural robustness testing.
6. Regeneration of research figures.

Recorded results can be inspected without additional LLM API calls.

Exact live reproduction may be affected by hosted model updates, API availability, and nondeterministic generation.

## Dataset Availability

The enterprise benchmark is synthetic and was constructed for this research.

Public retrieval experiments use the MultiHop-RAG benchmark.

Third-party source documents and benchmark data are excluded from this repository pending verification of redistribution permissions. They must be obtained from their original distribution source.

## Limitations

- The primary benchmark is synthetic and relatively small.
- External evaluation is LLM-based rather than independently human-validated.
- Conservative verification may produce incorrect abstentions.
- Citation-chain completeness remains challenging.
- Structural robustness tests reveal unresolved edge cases.
- Component comparisons are observational.
- Public benchmark evaluation is retrieval-only.
- Binary success improvements are not statistically significant in the reported paired comparisons.

## Citation

This repository accompanies the manuscript:

Source-Grounded Self-Correcting GraphRAG for Reliable Multi-Hop Question Answering.

Lahiri, S., Gupta, S., Singh, S., Jeyashankar, T., and Kamble, S. D. (2026).

Publication details will be updated following formal publication.

## Acknowledgements

Department of Artificial Intelligence and Data Sciences,
Indira Gandhi Delhi Technical University for Women,
New Delhi, India.

## Funding

No external funding was received for this research.

## Conflict of Interest

The authors declare no competing interests.

## License

Licensing information will be provided following confirmation
of author permissions and third-party redistribution requirements.
