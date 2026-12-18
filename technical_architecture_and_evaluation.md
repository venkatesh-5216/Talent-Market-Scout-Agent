# Talent Market Scout — Technical Architecture and Evaluation

## 1. System architecture

The application uses LangGraph to coordinate a job-market research workflow. The graph separates request validation, retrieval, relevance filtering, analysis, aggregation, and report generation into distinct stages.

```mermaid
flowchart TD
    A[Hiring request] --> B[Assess request]
    B -->|Incomplete or vague| C[Clarification interrupt]
    C -->|User response / resume| B
    B -->|Valid request| D[Plan search]
    D --> E[LLM tool-calling]
    E --> F[Adzuna search_jobs tool]
    F --> G[Collect and deduplicate postings]
    G --> H[Evaluate relevance]
    H -->|Insufficient relevant results| I[Broaden search]
    I --> E
    H -->|Sufficient or retry limit reached| J[Prepare analysis batches]
    J --> K[Structured batch analysis]
    K --> L[Validate evidence IDs]
    L --> M[Aggregate results]
    M --> N[Generate Pydantic market brief]
    N --> O[JSON and Markdown report]
```

The graph state is defined using a TypedDict. LangGraph's message reducer maintains conversation messages, while graph state carries the request, postings, batches, metrics, warnings, and final report.

The `search_jobs` function is exposed as a LangChain tool. The model can request retrieval, while the graph controls tool execution and collection. Retrieved postings are deduplicated by posting ID before analysis.

## 2. Human-in-the-loop

Vague or incomplete requests are paused using LangGraph's `interrupt()` mechanism. The application returns targeted clarification questions rather than guessing the user's intended role or location. The workflow resumes with `Command(resume=...)` using the same thread ID and checkpoint.

The sample runs demonstrate both paths:
- `sample_01_clear_request`: a sufficiently specific request proceeds without clarification.
- `sample_02_clarified_request`: a broad role pauses, receives a user answer, and resumes.

The current graph uses `MemorySaver`. Checkpoints support pause/resume during the running process, but are not durable across process restarts.

## 3. Analysis and evidence handling

The workflow filters postings for role and location relevance and can broaden the search up to the configured retry limit when the relevant sample is too small.

Large result sets are split into configurable batches. Each batch uses structured Pydantic output for qualitative demand observations, skills, and supporting posting IDs. Evidence IDs are checked against the IDs in that batch; unsupported references are discarded.

Aggregation combines evidence across batches. Skills are counted using distinct posting IDs to avoid duplicate counts. Salary calculations are deterministic and use the requested currency and period. The report includes the median, middle 50% range, and salary-disclosure rate when sufficient data is available.

## 4. Evaluation

The evaluation harness has two complementary layers:

1. **Deterministic checks:** validate report structure, sample counts, salary calculations, skill evidence, and other measurable output requirements. These checks are repeatable and suitable for regression testing.
2. **LLM-as-judge:** reviews a sample of retrieved postings and assesses role/location relevance, evidence grounding, and consistency of the hiring outlook. It also reports unsupported claims and concerns.

The judge is an additional quality check, not proof that a market estimate is representative or universally correct.

## 5. Validation performed

A live retrieval run completed successfully:
- 100 postings retrieved.
- 86 postings passed relevance filtering.
- Deterministic evaluation: 30 checks passed, 0 failed.
- LLM judge: overall assessment passed, with no unsupported claims reported.

The judge also identified employer concentration and inconsistent job titles as concerns. These are retained as limitations rather than hidden by the final score.

The integration workflow tests most recently reported 3 passing tests. An earlier full test-suite run reported 168 passing tests; the full suite should be rerun after the final changes.

## 6. Failure handling and limitations

The workflow records retrieval errors, warnings, and limitations in its run notes. Search retries are bounded, and analysis is divided into batches to avoid sending the entire result set into one analysis request.

Current limitations include:
- In-memory checkpointing does not survive process restarts.
- Batch analysis is sequential rather than parallel.
- Job-board coverage and salary disclosure depend on the external source.
- Employer concentration and inconsistent titles can bias a small sample.
- Conflicting salary values for duplicate posting IDs are not currently reconciled.

## 7. Next improvements

Potential improvements include durable checkpoint storage, parallel batch analysis with bounded concurrency, stronger salary-conflict handling, broader source coverage, and evaluation against a manually reviewed benchmark dataset.
