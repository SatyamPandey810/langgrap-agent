from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from IPython.display import Image


# define state
class BMIState(TypedDict):
    weight_kg: float
    hight_m: float
    bmi: float
    category: str


def calculate_bim(state: BMIState) -> BMIState:

    weight = state["weight_kg"]
    height = state["hight_m"]

    bmi = weight / (height**2)
    state["bmi"] = round(bmi, 2)
    return state


def label_bmi(state: BMIState) -> BMIState:
    bmi = state["bmi"]

    if bmi < 18.5:
        state["category"] = "Underweight"
    elif 18.5 <= bmi < 25:
        state["category"] = "Normal"
    elif 25 <= bmi < 30:
        state["category"] = "Overweight"
    else:
        state["category"] = "Obese"
    return state    


# define the graph
graph = StateGraph(BMIState)

# add nodes to your graph
graph.add_node("calculate_bmi", calculate_bim)
graph.add_node("label_bmi", label_bmi)

# add edges to your graph
graph.add_edge(START, "calculate_bmi")
graph.add_edge("calculate_bmi","label_bmi")
graph.add_edge("label_bmi", END)


# compile the graph
workflow = graph.compile()

# execute the graph
ouput = workflow.invoke({"weight_kg": 80, "hight_m": 1.73})
# Image(workflow.get_graph().draw_mermaid_png())
print(ouput)
