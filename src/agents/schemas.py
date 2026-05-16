from typing import Optional
from pydantic import BaseModel, Field

class AgentResponseAnswer(BaseModel):
    """
    Schema for the output of an agent's response to a question.
    This model captures the answer provided by the agent, its index in the list of answers,
    and the reasoning behind the answer."""
    
    answer_id : int = Field(
        ...,
        description="The index of the answer in the list of answers provided by the agent. indexs: 0, 1 and 2"
    )
    answer: str = Field(
        ...,
        description="The content of the answer provided by the agent. This is one of the multiple choices given in the question. Dont include other information such as reasoning or explanation in this field, only the answer itself."
    )

    reason: Optional[str] = Field(
        "no reason provided",
        description="The reasoning or explanation provided by the agent for the answer (e.g. research, statistic, analysis etc.)."
    )
