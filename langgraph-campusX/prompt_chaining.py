from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from typing import TypedDict


model = ChatOllama(model="llama3.2", temperature=0.7)


class BlogState(TypedDict):
    title: str
    outline: str
    content: str


def create_outline(state: BlogState) -> BlogState:
    # fetch title
    title = state["title"]

    # call llm gen outline
    prompt = f"Generate a detailed outline for a blog on the topic -{title} "
    outline = model.invoke(prompt)

    # update state
    state["outline"] = outline
    return state


def create_blog(state: BlogState) -> BlogState:
    title = state["title"]
    outline = state["outline"]

    prompt = f"Write a detailed blog on the title - {title} using the follwing outline \n {outline}"
    content = model.invoke(prompt).content
    state["content"] = content
    return state


graph = StateGraph(BlogState)

graph.add_node("create_outline", create_outline)
graph.add_node("create_blog", create_blog)

graph.add_edge(START, "create_outline")
graph.add_edge("create_outline", "create_blog")
graph.add_edge("create_blog", END)

workflow = graph.compile()

result = workflow.invoke({"title": "Rise of ai in india"})
print(result)

