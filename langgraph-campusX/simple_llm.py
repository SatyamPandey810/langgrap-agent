from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from typing import TypedDict


model = ChatOllama(model="llama3.2", temperature=0.7)


# create a state
class LLMState(TypedDict):
    question: str
    answer: str


def llm_qa(state: LLMState) -> LLMState:
    # extract the question from state
    question = state["question"]
    # form a prompt
    prompt = f"Answer the following question {question}"
    # ask that question to the llm
    answer = model.invoke(prompt).content
    # update the answer in the state
    state["answer"] = answer
    return state


# create a graph
graph = StateGraph(LLMState)

# add nodes
graph.add_node("llm_qa", llm_qa)

# add edges
graph.add_edge(START, "llm_qa")
graph.add_edge("llm_qa", END)

workflow = graph.compile()

result=workflow.invoke({'question':'explain noida life style as a software engineer'})
print(result)
