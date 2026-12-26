
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
import operator

model = ChatOllama(model="llama3.2", temperature=0.7)


# Structured output schema
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback for the essay")
    score: int = Field(description="Score out of 10", ge=0, le=10)


structured_model = model.with_structured_output(EvaluationSchema)


essay = """Artificial intelligence (AI) has moved from science-fiction
shorthand into the quiet plumbing of everyday life, enabling computers
to perceive patterns, learn from data, and assist with decisions.
"""


# State
class UPSCState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float


# Agent 1: Language evaluation
def evaluate_language(state: UPSCState):

    prompt = f"""
    Evaluate the language quality of this essay.
    Give detailed feedback and a score out of 10.

    Essay:
    {state['essay']}
    """

    output = structured_model.invoke(prompt)

    return {
        "language_feedback": output.feedback,
        "individual_scores": [output.score]
    }


# Agent 2: Analysis evaluation
def evaluate_analysis(state: UPSCState):

    prompt = f"""
    Evaluate the depth of analysis of this essay.
    Give detailed feedback and a score out of 10.

    Essay:
    {state['essay']}
    """

    output = structured_model.invoke(prompt)

    return {
        "analysis_feedback": output.feedback,
        "individual_scores": [output.score]
    }


# Agent 3: Clarity evaluation
def evaluate_thought(state: UPSCState):

    prompt = f"""
    Evaluate the clarity and logical flow of this essay.
    Give detailed feedback and a score out of 10.

    Essay:
    {state['essay']}
    """

    output = structured_model.invoke(prompt)

    return {
        "clarity_feedback": output.feedback,
        "individual_scores": [output.score]
    }


# Final evaluation
def final_evaluation(state: UPSCState):

    prompt = f"""
    Based on these three evaluations, provide overall feedback.

    Language feedback:
    {state['language_feedback']}

    Analysis feedback:
    {state['analysis_feedback']}

    Clarity feedback:
    {state['clarity_feedback']}
    """

    overall_feedback = model.invoke(prompt).content

    avg_score = sum(state["individual_scores"]) / len(
        state["individual_scores"]
    )

    return {
        "overall_feedback": overall_feedback,
        "avg_score": avg_score
    }


# Build graph
graph = StateGraph(UPSCState)

graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)


# Parallel execution
graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")


# Connect evaluators to final evaluation
graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")


graph.add_edge("final_evaluation", END)


# Compile
workflow = graph.compile()


# Execute
result = workflow.invoke({
    "essay": essay,
    "individual_scores": []
})

print("\nIndividual Scores:", result["individual_scores"])
print("Average Score:", result["avg_score"])
print("\nOverall Feedback:", result["overall_feedback"])
