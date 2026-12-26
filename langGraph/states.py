# so now we are creating a graph
# and the first thing create is a state


import os

# state typed DICT (most common approch)
from typing import TypedDict


class State(TypedDict):
    topic: str
    summary: str
    score: int


# pydantic approach
from pydantic import BaseModel, field_validator


class State(BaseModel):
    topic: str
    score: int
    summary: str = ""

    @field_validator
    def score_positive(cls, v):
        if v < 0:
            raise ValueError("Score must be positive")


# python dataclasses
from dataclasses import dataclass, field


@dataclass
class State:
    topic: str = ""
    summary: str
    message: list = field(default_factory=list)


from langGraph.graph import MessagesState


class State(MessagesState):
    # messages field is already included with add_messages reducer
    # just add your extra fields
    user_name: str
    language: str
