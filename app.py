
from __future__ import annotations

import json
import os
import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Talent Market Scout",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Load deployment secrets into environment variables
# Must happen before initializing the graph.
# ---------------------------------------------------------

SECRET_KEYS = [
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "EVAL_JUDGE_MODEL",
    "ADZUNA_APP_ID",
    "ADZUNA_APP_KEY",
    "ADZUNA_BASE_URL",
    "ADZUNA_COUNTRY",
    "ADZUNA_MAX_RETRIES",
    "ADZUNA_RETRY_BASE_SECONDS",
    "DEFAULT_TARGET_POSTINGS",
    "MIN_RELEVANT_POSTINGS",
    "MAX_SEARCH_RETRIES",
    "ANALYSIS_BATCH_SIZE",
    "REQUEST_TIMEOUT_SECONDS",
]

try:
    for key in SECRET_KEYS:
        value = st.secrets.get(key)

        if value is not None and str(value).strip():
            os.environ.setdefault(key, str(value))

except Exception:
    # Local execution can use the project's .env file.
    pass


from app.config import get_settings
from app.graph.builder import build_graph


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.2);
    }

    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 14px;
        background: linear-gradient(
            120deg,
            rgba(45, 91, 140, 0.16),
            rgba(91, 69, 150, 0.12)
        );
        border: 1px solid rgba(128,128,128,0.22);
        margin-bottom: 1.5rem;
    }

    .hero h1 {
        font-size: 2rem;
        margin-bottom: 0.35rem;
    }

    .hero p {
        color: #9AA7B5;
        margin-bottom: 0;
    }

    .section-label {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #8293A8;
        margin-bottom: 0.5rem;
    }

    .outlook {
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,0.25);
        padding: 1rem;
        margin: 0.5rem 0 1rem 0;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.18);
        padding: 0.8rem;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Graph initialization
# ---------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_agent():
    """
    Compile one graph instance.

    MemorySaver keeps checkpoints in memory. A stable thread ID
    is used to resume a clarification within the current session.
    """
    get_settings.cache_clear()
    return build_graph(enable_retrieval=True)


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def to_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    return {}


def to_list(value: Any) -> list:
    if isinstance(value, list):
        return value

    return []


def format_number(value: Any, decimals: int = 0) -> str:
    if value is None:
        return "Not available"

    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def format_salary(value: Any, currency: str) -> str:
    if value is None:
        return "Not available"

    return f"{currency} {format_number(value, 0)}"


def get_interrupt(result: dict) -> dict | None:
    """
    Extract the first LangGraph interruption payload.
    """
    interruptions = result.get("__interrupt__", ())

    for item in interruptions:
        payload = getattr(item, "value", None)

        if isinstance(payload, dict):
            return payload

    return None


def get_skill_rows(aggregated: dict, brief: dict) -> list[dict]:
    """
    Count each skill using distinct evidence posting IDs.
    """
    observations = to_list(
        aggregated.get("skill_observations")
    )

    counts: dict[str, set[str]] = {}

    for observation in observations:
        item = to_dict(observation)

        skill = str(item.get("skill", "")).strip()

        if not skill:
            continue

        ids = set(item.get("evidence_posting_ids", []))

        counts.setdefault(skill, set()).update(ids)

    if counts:
        return [
            {
                "Skill": skill,
                "Posting count": len(posting_ids),
            }
            for skill, posting_ids in sorted(
                counts.items(),
                key=lambda pair: (-len(pair[1]), pair[0].lower()),
            )
        ]

    recommendations = to_dict(
        brief.get("recommendations")
    )

    return [
        {"Skill": skill, "Posting count": None}
        for skill in recommendations.get("top_skills", [])
    ]


def build_export_json(result: dict) -> str:
    """
    Produce a downloadable JSON containing the actual
    report and execution metadata.
    """
    payload = {
        "final_brief": result.get("final_brief"),
        "markdown_report": result.get("markdown_report"),
        "execution_status": result.get("execution_status"),
        "relevance_metrics": result.get("relevance_metrics"),
        "retrieval_metadata": result.get("retrieval_metadata"),
        "warnings": result.get("warnings", []),
        "errors": result.get("errors", []),
    }

    return json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# ---------------------------------------------------------
# Session initialization
# ---------------------------------------------------------

DEFAULT_STATE = {
    "agent_result": None,
    "agent_config": None,
    "pending_questions": None,
    "execution_error": None,
    "request_data": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    st.title("🎯 Talent Market Scout")

    st.caption("AI-powered hiring market intelligence")

    st.divider()

    st.markdown("### Research workflow")

    st.markdown(
        """
        1. Define your hiring requirement.
        2. Retrieve real job postings.
        3. Clarify ambiguous requests.
        4. Analyze salary and skill demand.
        5. Generate a market research brief.
        """
    )

    st.divider()

    st.markdown("### Agent configuration")

    st.caption("Powered by LangGraph")

    st.caption("Job data: Adzuna API")

    st.caption("Analysis: Gemini")

    st.caption("Reports: Pydantic-validated")

    if st.button("＋ New research", use_container_width=True):
        for key in DEFAULT_STATE:
            st.session_state[key] = DEFAULT_STATE[key]

        st.rerun()

    st.divider()

    st.caption("Talent Market Scout · Research assistant")


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="section-label">Talent intelligence platform</div>
        <h1>Understand your hiring market.</h1>
        <p>
            Retrieve real job postings, evaluate market demand,
            analyze compensation, and identify priority skills.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Request form
# ---------------------------------------------------------

st.markdown("## Start market research")

st.write(
    "Describe the role and location you want to investigate. "
    "The agent will ask for clarification if required."
)

with st.form("market_request_form"):

    col1, col2 = st.columns(2)

    with col1:
        role = st.text_input(
            "Job role",
            placeholder="e.g. Python Backend Developer",
            help="Enter a specific role or a broader role for clarification.",
        )

        location = st.text_input(
            "Location",
            value="Bengaluru, India",
            placeholder="e.g. Bengaluru, India",
        )

        seniority = st.selectbox(
            "Seniority",
            [
                "Any",
                "Intern",
                "Entry level",
                "Junior",
                "Mid level",
                "Senior",
                "Lead",
            ],
        )

    with col2:
        work_mode = st.selectbox(
            "Work arrangement",
            [
                "Any",
                "Remote",
                "Hybrid",
                "On-site",
            ],
        )

        currency = st.selectbox(
            "Salary currency",
            ["INR", "USD", "EUR", "GBP"],
        )

        salary_period = st.selectbox(
            "Salary period",
            ["Yearly", "Monthly", "Hourly"],
        )

    request = {
        "role": role.strip() or None,
        "location": location.strip() or None,
        "seniority": (
            None if seniority == "Any" else seniority
        ),
        "work_mode": work_mode.lower().replace("-", "_"),
        "currency": currency,
        "salary_period": salary_period.lower(),
    }

    submitted = st.form_submit_button(
        "Generate market report",
        type="primary",
        use_container_width=True,
    )


# ---------------------------------------------------------
# Start graph execution
# ---------------------------------------------------------

if submitted:

    if not role.strip() and not location.strip():
        st.error("Enter at least a job role or a location.")
    else:

        try:
            graph = get_agent()

            thread_id = str(uuid.uuid4())

            config = {
                "configurable": {
                    "thread_id": thread_id,
                }
            }

            request = {
                "role": role.strip() or None,
                "location": location.strip() or None,
                "seniority": (
                    None if seniority == "Any" else seniority
                ),
                "work_mode": work_mode.lower().replace("-", "_"),
                "currency": currency,
                "salary_period": salary_period.lower(),
            }

            st.session_state.agent_config = config
            st.session_state.request_data = request
            st.session_state.execution_error = None
            st.session_state.pending_questions = None

            initial_state = {
                "request": request,
            }

            with st.spinner(
                "The agent is evaluating your request and running research..."
            ):
                result = graph.invoke(
                    initial_state,
                    config=config,
                )

            st.session_state.agent_result = result

            interruption = get_interrupt(result)

            if interruption:
                st.session_state.pending_questions = interruption

            st.rerun()

        except Exception as exc:
            import logging

            logging.exception(
                "Talent Market Scout execution failed"
            )

            st.session_state.agent_result = None

            error_message = str(exc).upper()

            transient_errors = (
                "503",
                "UNAVAILABLE",
                "429",
                "RESOURCE_EXHAUSTED",
                "500",
                "502",
                "504",
            )

            if any(
                code in error_message
                for code in transient_errors
            ):
                friendly_message = (
                    "The AI service is temporarily unavailable. "
                    "Please try again shortly."
                )
            else:
                friendly_message = (
                    "The agent encountered an unexpected error. "
                    "Please check the application logs."
                )

            st.session_state.execution_error = friendly_message
            st.error(friendly_message)

# ---------------------------------------------------------
# Human-in-the-loop clarification
# ---------------------------------------------------------

pending = st.session_state.pending_questions

if pending:

    st.divider()

    st.markdown("## Additional information required")

    st.info(
        pending.get(
            "message",
            "The agent needs more information before continuing.",
        )
    )

    questions = pending.get("questions", [])

    st.write(
        "Please answer the following questions. "
        "The agent will resume from its saved checkpoint."
    )

    answers = {}

    with st.form("clarification_form"):

        for question in questions:

            question_id = question.get("question_id")
            question_text = question.get("question", question_id)
            reason = question.get("reason", "")

            st.markdown(f"**{question_text}**")

            if reason:
                st.caption(reason)

            current_value = (
                st.session_state.request_data.get(question_id, "")
                if st.session_state.request_data
                else ""
            )

            answers[question_id] = st.text_input(
                question_text,
                value=str(current_value or ""),
                key=f"answer_{question_id}",
                label_visibility="collapsed",
            )

        resume_clicked = st.form_submit_button(
            "Submit answers and continue",
            type="primary",
            use_container_width=True,
        )

    if resume_clicked:

        missing = [
            key
            for key, value in answers.items()
            if not value.strip()
        ]

        if missing:
            st.warning("Please answer all clarification questions.")

        else:
            try:
                graph = get_agent()

                with st.spinner(
                    "Resuming the agent and continuing market research..."
                ):
                    result = graph.invoke(
                        Command(resume=answers),
                        config=st.session_state.agent_config,
                    )

                st.session_state.agent_result = result

                interruption = get_interrupt(result)

                st.session_state.pending_questions = interruption

                st.rerun()

            except Exception as exc:
                st.session_state.execution_error = str(exc)
                st.error("The agent could not resume.")
                st.exception(exc)


# ---------------------------------------------------------
# Error handling
# ---------------------------------------------------------

if st.session_state.execution_error:
    st.error(st.session_state.execution_error)


# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

result = st.session_state.agent_result

if result and not st.session_state.pending_questions:

    brief = to_dict(result.get("final_brief"))

    if brief:

        st.divider()

        st.markdown("## Market research results")

        request = st.session_state.request_data or {}

        st.caption(
            f"{request.get('role', 'Role')} · "
            f"{request.get('location', 'Location')}"
        )

        # -------------------------------------------------
        # Top-level metrics
        # -------------------------------------------------

        relevance = to_dict(
            result.get("relevance_metrics")
        )

        retrieval = to_dict(
            result.get("retrieval_metadata")
        )

        aggregated = to_dict(
            result.get("aggregated_results")
        )

        notes = to_dict(
            brief.get("run_notes")
        )

        analyzed = notes.get("postings_analyzed", 0)

        retrieved = (
            relevance.get("retrieved_count")
            or retrieval.get("returned_count")
            or analyzed
        )

        relevant = (
            relevance.get("eligible_count")
            or relevance.get("eligible_posting_count")
        )

        if relevant is None:
            relevant = analyzed

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Jobs retrieved",
            format_number(retrieved),
        )

        col2.metric(
            "Relevant jobs",
            format_number(relevant),
        )

        col3.metric(
            "Jobs analyzed",
            format_number(analyzed),
        )

        col4.metric(
            "Salary disclosure",
            f"{format_number(brief.get('salary_disclosure_rate'), 1)}%",
        )

        # -------------------------------------------------
        # Market summary and outlook
        # -------------------------------------------------

        st.markdown("### Market summary")

        st.write(brief.get("summary", "No summary available."))

        outlook = brief.get(
            "hiring_outlook",
            "Not available",
        )

        st.markdown(
            f"""
            <div class="outlook">
                <div class="section-label">Hiring outlook</div>
                <h3>{outlook}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write(
            brief.get(
                "hiring_outlook_reason",
                "",
            )
        )

        # -------------------------------------------------
        # Tabs
        # -------------------------------------------------

        overview_tab, skills_tab, insights_tab, notes_tab = st.tabs(
            [
                "Compensation",
                "Skills",
                "Market insights",
                "Research notes",
            ]
        )

        # -------------------------------------------------
        # Compensation
        # -------------------------------------------------

        with overview_tab:

            st.markdown("### Compensation analysis")

            salary = to_dict(
                aggregated.get("salary_statistics")
            )

            recommendation = to_dict(
                to_dict(brief.get("recommendations")).get("salary_band")
            )

            salary_currency = (
                salary.get("currency")
                or recommendation.get("currency")
                or request.get("currency", "INR")
            )

            salary_period = (
                salary.get("period")
                or recommendation.get("period")
                or request.get("salary_period", "yearly")
            )

            median = salary.get("median")
            lower = salary.get("lower_quartile")
            upper = salary.get("upper_quartile")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Median salary",
                format_salary(median, salary_currency),
            )

            c2.metric(
                "25th percentile",
                format_salary(lower, salary_currency),
            )

            c3.metric(
                "75th percentile",
                format_salary(upper, salary_currency),
            )

            st.caption(
                f"Salary period: {salary_period}. "
                f"Salary evidence count: "
                f"{recommendation.get('evidence_count', salary.get('disclosed_salary_count', 0))}."
            )

            if median is None:
                st.info(
                    "The available postings did not provide sufficient "
                    "valid salary data for a median estimate."
                )

        # -------------------------------------------------
        # Skills
        # -------------------------------------------------

        with skills_tab:

            st.markdown("### Most requested skills")

            skill_rows = get_skill_rows(
                aggregated,
                brief,
            )

            if skill_rows:

                st.dataframe(
                    skill_rows,
                    use_container_width=True,
                    hide_index=True,
                )

                chart_rows = [
                    row
                    for row in skill_rows
                    if row["Posting count"] is not None
                ]

                if chart_rows:
                    st.markdown("#### Skills by posting count")

                    st.bar_chart(
                        chart_rows,
                        x="Skill",
                        y="Posting count",
                        horizontal=True,
                    )

            else:
                st.info("No validated skill observations are available.")

        # -------------------------------------------------
        # Market insights
        # -------------------------------------------------

        with insights_tab:

            st.markdown("### Demand observations")

            insights = to_list(
                brief.get("insights")
            )

            if insights:

                for index, raw_insight in enumerate(insights, start=1):

                    insight = to_dict(raw_insight)

                    with st.expander(
                        f"{index}. {insight.get('claim', 'Market observation')}",
                        expanded=index == 1,
                    ):

                        st.write(
                            insight.get("explanation", "")
                        )

                        a, b, c = st.columns(3)

                        a.metric(
                            "Posting count",
                            insight.get("posting_count", 0),
                        )

                        b.metric(
                            "Sample size",
                            insight.get("sample_size", 0),
                        )

                        b.write(
                            f"Confidence: **{insight.get('confidence', 'Unknown').title()}**"
                        )

                        c.metric(
                            "Evidence IDs",
                            len(insight.get("evidence_posting_ids", [])),
                        )

            else:
                st.info(
                    "No reliable demand observations were generated."
                )

        # -------------------------------------------------
        # Research notes
        # -------------------------------------------------

        with notes_tab:

            st.markdown("### Research execution")

            st.write(
                f"**Execution status:** "
                f"{result.get('execution_status', 'Unknown')}"
            )

            st.write(
                f"**Search attempts:** "
                f"{notes.get('search_attempts', 0)}"
            )

            for label, key in [
                ("Questions asked", "questions_asked"),
                ("Assumptions", "assumptions"),
                ("Limitations", "limitations"),
            ]:

                st.markdown(f"#### {label}")

                values = notes.get(key, [])

                if values:
                    for value in values:
                        st.markdown(f"- {value}")
                else:
                    st.caption("None recorded.")

            st.markdown("#### Clarification answers")

            clarification_answers = notes.get(
                "answers_given",
                {},
            )

            if clarification_answers:
                for question, answer in clarification_answers.items():
                    st.write(f"**{question}:** {answer}")
            else:
                st.caption("No clarification was required.")

            warnings = to_list(result.get("warnings"))
            errors = to_list(result.get("errors"))

            if warnings:
                st.warning("Execution warnings")

                for warning in warnings:
                    st.write(f"- {warning}")

            if errors:
                st.error("Execution errors")

                for error in errors:
                    st.write(f"- {error}")

        # -------------------------------------------------
        # Recommendations
        # -------------------------------------------------

        st.divider()

        st.markdown("## Hiring recommendations")

        recommendations = to_dict(
            brief.get("recommendations")
        )

        st.write(
            "**Suggested job title:** "
            + str(
                recommendations.get(
                    "suggested_job_title",
                    request.get("role", "Not available"),
                )
            )
        )

        salary_band = to_dict(
            recommendations.get("salary_band")
        )

        st.write(
            "**Suggested salary band:** "
            f"{format_salary(salary_band.get('minimum'), salary_band.get('currency', salary_currency))}"
            " – "
            f"{format_salary(salary_band.get('maximum'), salary_band.get('currency', salary_currency))}"
        )

        st.write(
            "**Priority skills:** "
            + (
                ", ".join(recommendations.get("top_skills", []))
                or "Not available"
            )
        )

        # -------------------------------------------------
        # Downloads
        # -------------------------------------------------

        st.divider()

        st.markdown("## Export your research")

        markdown_report = result.get("markdown_report") or ""

        json_report = build_export_json(result)

        d1, d2 = st.columns(2)

        with d1:
            st.download_button(
                "Download Markdown report",
                data=markdown_report,
                file_name="talent_market_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with d2:
            st.download_button(
                "Download JSON report",
                data=json_report,
                file_name="talent_market_report.json",
                mime="application/json",
                use_container_width=True,
            )

        with st.expander("View complete Markdown report"):
            st.markdown(markdown_report)

        with st.expander("View structured report JSON"):
            st.json(brief)

    else:
        st.warning(
            "The graph returned a result, but no final market brief was found."
        )

