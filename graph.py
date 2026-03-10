from agents.chat_agent import Chatting_agent
from agents.data_analysis import data_analysis_agent
from agents.plaining_agent import planning_agent
from agents.prediction_agent import training_agent
from agents.visualization_agent import visualization_agent
from state.state import AgentState
from routes.route import route_after_analysis, route_node

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


def build_workflow():

    graph = StateGraph(AgentState)

    # nodes
    graph.add_node("planning", planning_agent)
    graph.add_node("data", data_analysis_agent)
    graph.add_node("visualization", visualization_agent)
    graph.add_node("training", training_agent)
    graph.add_node("chatting", Chatting_agent)

    # start
    graph.add_edge(START, "planning")

    # first routing
    graph.add_conditional_edges(
        "planning",
        route_node,
        {
            "chat": "chatting",
            "analysis": "data"
        }
    )

    # second routing
    graph.add_conditional_edges(
        "data",
        route_after_analysis,
        {
            "prediction": "training",
            "visualization": "visualization"
        }
    )

    # end edges
    graph.add_edge("training", END)
    graph.add_edge("visualization", END)
    graph.add_edge("chatting", END)

    return graph.compile()