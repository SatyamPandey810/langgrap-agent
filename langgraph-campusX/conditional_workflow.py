
from langgraph.graph import StateGraph, START, END
from typing import Literal, TypedDict


class QuadState(TypedDict):
    a: int
    b: int
    c: int
    equation: str
    discriminant: float
    result: str


def show_equation(state: QuadState):
    equation = f"{state['a']}x² + {state['b']}x + {state['c']} = 0"
    return {"equation": equation}


def calculate_discriminant(state: QuadState):
    discriminant = state["b"] ** 2 - (
        4 * state["a"] * state["c"]
    )
    return {"discriminant": discriminant}


def real_roots(state: QuadState):
    d = state["discriminant"]

    root1 = (-state["b"] + d ** 0.5) / (2 * state["a"])
    root2 = (-state["b"] - d ** 0.5) / (2 * state["a"])

    result = f"The roots are {root1} and {root2}"
    return {"result": result}


def repeated_roots(state: QuadState):
    root = -state["b"] / (2 * state["a"])

    result = f"Only repeating root is {root}"
    return {"result": result}


def no_real_roots(state: QuadState):
    return {"result": "No real roots"}


def check_condition(
    state: QuadState,
) -> Literal["real_roots", "repeated_roots", "no_real_roots"]:

    if state["discriminant"] > 0:
        return "real_roots"

    elif state["discriminant"] == 0:
        return "repeated_roots"

    else:
        return "no_real_roots"


# Create graph
graph = StateGraph(QuadState)

# Register nodes
graph.add_node("show_equation", show_equation)
graph.add_node("calculate_discriminant", calculate_discriminant)
graph.add_node("real_roots", real_roots)
graph.add_node("repeated_roots", repeated_roots)
graph.add_node("no_real_roots", no_real_roots)

# Define edges
graph.add_edge(START, "show_equation")
graph.add_edge("show_equation", "calculate_discriminant")

# Conditional routing
graph.add_conditional_edges(
    "calculate_discriminant",
    check_condition
)

graph.add_edge("real_roots", END)
graph.add_edge("repeated_roots", END)
graph.add_edge("no_real_roots", END)

# Compile
workflow = graph.compile()

# Visualize
png_data = workflow.get_graph().draw_mermaid_png()

with open("upsc_workflow.png", "wb") as file:
    file.write(png_data)

print("Workflow image generated successfully!")
# Execute
result = workflow.invoke({
    "a": 4,
    "b": -5,
    "c": -4
})

print(result)
