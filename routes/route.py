from state.state import AgentState

def route_node(state):

    mode = state.get("mode")

    if mode == "chat":
        return "chat"

    elif mode in ["visualization", "prediction"]:
        return "analysis"

    # fallback
    return "chat"
    

def route_after_analysis(state):

    mode = state.get("mode")

    if mode == "prediction":
        return "prediction"

    elif mode == "visualization":
        return "visualization"