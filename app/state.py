"""The agent's state: everything the graph remembers while it works (Day 9)."""
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # Chat history. add_messages appends new messages instead of replacing the list.
    messages: Annotated[list[BaseMessage], add_messages]
    # A risky action waiting for a human "yes" (Day 11), e.g. sending a message or a payment.
    pending_action: dict[str, Any] | None
    # Set to True by a human (or your channel) to let the pending action run.
    approved: bool
