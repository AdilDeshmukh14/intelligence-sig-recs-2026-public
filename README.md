# Intelligence SIG recruitment — interview review

This repository presents selected recruitment work for interview discussion. It is a partial review portfolio, not a claim that all mandatory recruitment tasks are included.

## 🔗 Code & Project Navigation

### Mandatory Tasks

**1. Collaborative Filtering**

- [Implementation — `run_cf.py`](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/run_cf.py)
- [Tests — `test_cf.py`](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/test_cf.py)

**2. Neural CTR**

- [Implementation — `run_ctr.py`](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/run_ctr.py)
- [Tests — `test_ctr.py`](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/test_ctr.py)

**3. DLRM**

- [Implementation — `run_dlrm.py`](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/run_dlrm.py)
- [Tests — `test_dlrm.py`](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/test_dlrm.py)

**4. Shopee Product Matching**

- [Source code](mandatory-tasks/shopee-product-matching/src/)
- [Matching implementation](mandatory-tasks/shopee-product-matching/src/matching.py)
- [Reporting](mandatory-tasks/shopee-product-matching/src/reporting.py)
- [Tests](mandatory-tasks/shopee-product-matching/src/test_matching.py)

### Elective / Non-Mandatory

**Neural ODEs**

- [Implementation](non-mandatory-tasks/neural-odes/model.py)
- [Data pipeline](non-mandatory-tasks/neural-odes/data.py)
- [Tests](non-mandatory-tasks/neural-odes/test_ode.py)

Start with the links above to inspect the implementation directly; the full project structure, experiments, results, and documentation are organized in the folders below.

| Included work | Start here |
| --- | --- |
| Mandatory 1: collaborative filtering, Neural CTR, DLRM | [Overview](mandatory-tasks/recommender-systems-cf-to-dlrm/README.md) |
| Mandatory 3: Shopee product matching | [Execution and design](mandatory-tasks/shopee-product-matching/GUIDE.md) |
| Elective: Neural ODEs | [Task README](non-mandatory-tasks/neural-odes/README.md) |

Each task retains its recorded results, reports, limitations and reproduction instructions. Other elective folders contain organizer task prompts and are not presented as completed submissions. Publication checks are recorded in `submission/PUBLIC-REVIEW.md`. This copy starts with one publication snapshot; it does not reproduce incremental development history.

The recommender's `02_NeuralCTR` is a required subtask used by DLRM and remains included. Its numbering is local to the recommender task.

Use task guides for dependencies and supply explicit external data, artifact and output directories. Raw datasets and model artifacts are not intended for upload. The original recruitment instructions required private submission; this interview portfolio does not replace that submission procedure.
