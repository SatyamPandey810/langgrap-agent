
from langgraph.graph import StateGraph, START, END
from typing import Literal, TypedDict
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


model = ChatOllama(model="llama3.2", temperature=0.7)


# Sentiment schema
class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the review"
    )


# Diagnosis schema
class DiagnosisOutputSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(
        description="Category of issue mentioned in the review"
    )

    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(
        description="Emotional tone expressed by the user"
    )

    urgency: Literal["low", "medium", "high"] = Field(
        description="How urgent or critical the issue appears to be"
    )


structured_model = model.with_structured_output(SentimentSchema)
structured_model2 = model.with_structured_output(DiagnosisOutputSchema)


# Graph state
class ReviewState(TypedDict):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str


# Node 1: Find sentiment
def find_sentiment(state: ReviewState):

    prompt = f"""
    Analyze the sentiment of the following customer review.

    Review: {state['review']}

    Classify it as positive or negative.
    """

    output = structured_model.invoke(prompt)

    return {"sentiment": output.sentiment}


# Node 2: Positive response
def positive_response(state: ReviewState):

    prompt = f"""
    Write a warm thank-you message in response to this review:

    {state['review']}

    Also, kindly ask the user to leave feedback on our website.
    """

    response = model.invoke(prompt).content

    return {"response": response}


# Node 3: Diagnose negative review
def run_diagnosis(state: ReviewState):

    prompt = f"""
    Diagnose this negative customer review:

    {state['review']}

    Identify:
    1. issue_type
    2. tone
    3. urgency
    """

    output = structured_model2.invoke(prompt)

    return {"diagnosis": output.model_dump()}


# Node 4: Negative response
def negative_response(state: ReviewState):

    diagnosis = state["diagnosis"]

    prompt = f"""
    You are a professional customer support assistant.

    The customer reported a '{diagnosis['issue_type']}' issue.
    Their emotional tone is '{diagnosis['tone']}'.
    The urgency level is '{diagnosis['urgency']}'.

    Original review:
    {state['review']}

    Write an empathetic and helpful resolution message.
    Acknowledge the problem and suggest an appropriate next step.
    """

    response = model.invoke(prompt).content

    return {"response": response}


# Conditional routing
def check_sentiment(
    state: ReviewState
) -> Literal["positive_response", "run_diagnosis"]:

    if state["sentiment"] == "positive":
        return "positive_response"

    else:
        return "run_diagnosis"


# Build graph
graph = StateGraph(ReviewState)

graph.add_node("find_sentiment", find_sentiment)
graph.add_node("positive_response", positive_response)
graph.add_node("run_diagnosis", run_diagnosis)
graph.add_node("negative_response", negative_response)


# Edges
graph.add_edge(START, "find_sentiment")

graph.add_conditional_edges(
    "find_sentiment",
    check_sentiment
)

graph.add_edge("positive_response", END)

graph.add_edge("run_diagnosis", "negative_response")
graph.add_edge("negative_response", END)


# Compile
workflow = graph.compile()


# Execute
result = workflow.invoke({
    "review": "The product is really bad. It is very slow and crashes frequently."
})

print("\nFinal Result:")
print(result)


# Visualize workflow
png_data = workflow.get_graph().draw_mermaid_png()

with open("review_workflow.png", "wb") as file:
    file.write(png_data)

print("\nWorkflow image generated successfully!")
