from langgraph.graph import StateGraph, START, END
from typing import TypedDict


class BatsmanState(TypedDict):
    runs: int
    balls: int
    fours: int
    six: int

    sr: float
    bpb: float
    bundary_percent: float
    summary: str


def calculate_sr(state: BatsmanState):
    sr = (state["runs"] / state["balls"]) * 100
    # state["sr"] = sr
    return {"sr": sr}


def calculate_bpb(state: BatsmanState):
    bpb = state["balls"] / (state["fours"] + state["six"])
    # state["bpb"] = bpb
    return {"bpb": bpb}


def calculate_boundary_percent(state: BatsmanState):
    boundry_perchent = ((state["fours"] * 4 + state["six"] * 6) / state["runs"]) * 100
    # state["bundary_percent"] = boundry_perchent
    return {"bundary_percent": boundry_perchent}


def summary(state: BatsmanState):
    summary = f"""
    Strike Rate - {state["sr"]} \n
    Balls per boundary - {state["bundary_percent"]}
    Boundary percent - {state["bundary_percent"]}    
    """
    # state["summary"] = summary
    return {"summary": summary}


graph = StateGraph(BatsmanState)

graph.add_node("calculate_sr", calculate_sr)
graph.add_node("calculate_bpb", calculate_bpb)
graph.add_node("calculate_boundary_percent", calculate_boundary_percent)
graph.add_node("summary", summary)

# edges
graph.add_edge(START, "calculate_sr")
graph.add_edge(START, "calculate_bpb")
graph.add_edge(START, "calculate_boundary_percent")

graph.add_edge("calculate_sr", "summary")
graph.add_edge("calculate_bpb", "summary")
graph.add_edge("calculate_boundary_percent", "summary")

graph.add_edge("summary", END)

workflow = graph.compile()
result = workflow.invoke({"runs": 100, "balls": 50, "fours": 6, "six": 4})
print(result)
