
from app.graph.builder import build_graph
from langgraph.graph import END, START, StateGraph

from app.graph.builder import (
    prepare_analysis_batches_node,
    route_after_batch_analysis,
    route_after_batch_preparation,
)
from app.graph.state import ScoutState

class FakeChatModel:
    def bind_tools(self, tools):
        return object()


def test_production_graph_contains_batch_loop_edges(monkeypatch):
    monkeypatch.setattr(
        "app.graph.builder.ChatGoogleGenerativeAI",
        lambda **kwargs: FakeChatModel(),
    )

    graph = build_graph(enable_retrieval=True)
    graph_view = graph.get_graph()

    edges = {
        (edge.source, edge.target)
        for edge in graph_view.edges
    }

    assert ("prepare_analysis_batches", "analyze_batch") in edges
    assert ("prepare_analysis_batches", "aggregate_results") in edges
    assert ("analyze_batch", "aggregate_results") in edges
    assert ("aggregate_results", "generate_report") in edges
    assert ("generate_report", "__end__") in edges

    assert ("analyze_batch", "analyze_batch") in edges


def test_batch_loop_processes_all_batches():
    processed_batches = []

    def fake_analyze_batch(state):
        batch_index = state["current_batch_index"]
        processed_batches.append(batch_index)

        return {
            "current_batch_index": batch_index + 1,
        }

    workflow = StateGraph(ScoutState)

    workflow.add_node(
        "prepare_analysis_batches",
        prepare_analysis_batches_node,
    )
    workflow.add_node("analyze_batch", fake_analyze_batch)

    workflow.add_edge(START, "prepare_analysis_batches")

    workflow.add_conditional_edges(
        "prepare_analysis_batches",
        route_after_batch_preparation,
        {
            "analyze": "analyze_batch",
            "finish": END,
        },
    )

    workflow.add_conditional_edges(
        "analyze_batch",
        route_after_batch_analysis,
       {
        "analyze": "analyze_batch",
        "aggregate": END,
       },
    )

    graph = workflow.compile()

    postings = [
        {"posting_id": f"job-{i}"}
        for i in range(120)
    ]

    result = graph.invoke({
        "eligible_postings": postings,
        "current_batch_index": 0,
    })

    assert processed_batches == [0, 1, 2]
    assert result["current_batch_index"] == 3
    assert len(result["analysis_batches"]) == 3
