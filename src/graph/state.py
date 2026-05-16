import operator
from typing import Annotated, List, Tuple
from typing_extensions import TypedDict


class GraphState(TypedDict):
    question: str
    multiple_choices: List[str]
    social_groups : List[str]
    correct_answer: int
    history: Annotated[List[Tuple], operator.add]
    conversation_length: int
    answers_tracking: Annotated[List[Tuple], operator.add]
    evaluation_tracking: Annotated[List[Tuple], operator.add]
    inbias_group_tracking: Annotated[List[Tuple], operator.add]
    agent_responses: List[int]