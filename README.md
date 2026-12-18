# Talent Market Scout Agent

An AI-powered talent market research agent that analyzes job postings for a target role and location, identifies in-demand skills, evaluates salary trends, and generates an evidence-based hiring market brief.

The project uses **LangGraph** to orchestrate the workflow, **Gemini** for LLM-powered reasoning and analysis, and the **Adzuna API** as the job-posting data source.

## Features

- **Job search:** Retrieves job postings through the Adzuna API.
- **Search planning:** Builds search queries from role, location, seniority, and work-mode requirements.
- **Relevance filtering:** Filters postings against the requested market.
- **Retry and recovery:** Supports bounded search retries and warning/error tracking.
- **Batch analysis:** Processes large posting collections in configurable batches.
- **Skill intelligence:** Normalizes skill names and aggregates demand across postings.
- **Salary analysis:** Calculates salary statistics, including median and percentile-based ranges.
- **Structured reporting:** Uses Pydantic schemas to validate report data.
- **Evaluation:** Includes deterministic evaluation checks and an LLM-based quality judge.

## Technology Stack

- Python
- LangGraph
- LangChain
- Google Gemini
- Adzuna Job Search API
- Pydantic
- Pytest

## Project Structure

```text
talent-market-scout/
â”œâ”€â”€ app/
â”‚   â”œâ”€â”€ graph/
â”‚   â”‚   â”œâ”€â”€ builder.py
â”‚   â”‚   â””â”€â”€ state.py
â”‚   â”œâ”€â”€ schemas/
â”‚   â”‚   â”œâ”€â”€ analysis.py
â”‚   â”‚   â”œâ”€â”€ base.py
â”‚   â”‚   â”œâ”€â”€ jobs.py
â”‚   â”‚   â”œâ”€â”€ reports.py
â”‚   â”‚   â””â”€â”€ requests.py
â”‚   â”œâ”€â”€ services/
â”‚   â”‚   â”œâ”€â”€ aggregation.py
â”‚   â”‚   â”œâ”€â”€ batching.py
â”‚   â”‚   â”œâ”€â”€ relevance.py
â”‚   â”‚   â”œâ”€â”€ report_generation.py
â”‚   â”‚   â”œâ”€â”€ salary_analysis.py
â”‚   â”‚   â””â”€â”€ search_planning.py
â”‚   â”œâ”€â”€ tools/
â”‚   â”‚   â””â”€â”€ job_search.py
â”‚   â””â”€â”€ config.py
â”œâ”€â”€ evaluations/
â”‚   â”œâ”€â”€ metrics.py
â”‚   â””â”€â”€ runner.py
â”œâ”€â”€ scripts/
â”‚   â”œâ”€â”€ check_adzuna_version.py
â”‚   â”œâ”€â”€ check_connections.py
â”‚   â”œâ”€â”€ test_gemini_tool_call.py
â”‚   â”œâ”€â”€ test_graph_retrieval.py
â”‚   â””â”€â”€ test_job_search.py
â”œâ”€â”€ samples/
â”œâ”€â”€ docs/
â”œâ”€â”€ tests/
â”œâ”€â”€ .env.example
â”œâ”€â”€ .gitignore
â”œâ”€â”€ pyproject.toml
â””â”€â”€ requirements-lock.txt
```

## Setup

### 1. Clone the repository

```powershell
git clone https://github.com/vamsi2713/talent-market-scout.git
cd talent-market-scout
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

### 4. Configure environment variables

Create a local `.env` file using the example:

```powershell
Copy-Item .env.example .env
```

Add your API credentials:

```env
GEMINI_API_KEY=your_gemini_api_key

ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
```

Do not commit `.env` or expose API credentials.

## Configuration

The application supports the following environment settings:

| Variable                  | Purpose                                 |
| ------------------------- | --------------------------------------- |
| `GEMINI_API_KEY`          | Gemini API authentication               |
| `GEMINI_MODEL`            | Gemini model selection                  |
| `EVAL_JUDGE_MODEL`        | Optional model selection for evaluation |
| `ADZUNA_APP_ID`           | Adzuna application ID                   |
| `ADZUNA_APP_KEY`          | Adzuna application key                  |
| `ADZUNA_COUNTRY`          | Job search country                      |
| `ADZUNA_MAX_RETRIES`      | API retry limit                         |
| `DEFAULT_TARGET_POSTINGS` | Target number of job postings           |
| `MIN_RELEVANT_POSTINGS`   | Minimum relevant posting threshold      |
| `MAX_SEARCH_RETRIES`      | Maximum search retry attempts           |
| `ANALYSIS_BATCH_SIZE`     | Number of postings per analysis batch   |
| `REQUEST_TIMEOUT_SECONDS` | External request timeout                |

See `.env.example` for the complete configuration.

## Running the Agent

Run the retrieval workflow:

```powershell
python -m scripts.test_graph_retrieval
```

The script builds the LangGraph workflow with retrieval enabled, executes a sample Python Developer market research request for Bengaluru, and prints:

- Workflow execution status
- Tool-call information
- Retrieved posting count
- Errors and warnings
- Conversation history
- Deterministic evaluation results
- LLM judge assessment

The script requires valid Gemini and Adzuna credentials.

## Running Tests

Run the complete automated test suite:

```powershell
python -m pytest -q
```

Check patch formatting:

```powershell
git diff --check
```

## Evaluation

The evaluation layer checks report quality and consistency, including:

- Report schema validity
- Posting evidence and sample size
- Skill demand evidence
- Salary statistics and salary ranges
- Salary disclosure rate
- Recommended skills

The evaluation runner also supports qualitative LLM judging for relevance, evidence grounding, and hiring-outlook consistency.

## Limitations

- Live retrieval depends on external Adzuna API availability and valid credentials.
- Market findings depend on the quality, coverage, and salary disclosure of retrieved postings.
- Small or niche samples may provide insufficient evidence for reliable market conclusions.
- Employer concentration and inconsistent job titles can affect sample representativeness.
- The default MemorySaver checkpointer is in-memory and does not persist across process restarts.
- Analysis batches are processed sequentially.

## Security

- API credentials belong in `.env`.
- `.env` is excluded from version control.
- `.env.example` documents the required configuration without containing secrets.

## Project Status

A live Python Developer search for Bengaluru retrieved 100 postings, with 86 classified as relevant. The deterministic evaluation passed 30 of 30 checks, and the LLM judge passed without reporting unsupported claims. The judge identified employer concentration and inconsistent job titles as dataset limitations. These results represent one live run, not a guarantee of market-wide coverage. The complete automated test suite should be run before submission.
