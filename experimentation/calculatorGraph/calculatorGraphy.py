from calculatorTools import tools, model_with_tools, tool_by_name
from langchain.messages import AnyMessage
from langchain.messages import SystemMessage
from langchain.messages import ToolMessage
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, Annotated
from typing import Literal
import operator

"""
State:
This is the shared data your graph carries from node to node
Each node reads what's on it, does some work, and writes updates back
"""
class MessagesState(TypedDict):
    # The conversation so far
    messages: Annotated[list[AnyMessage], operator.add]
    # The amount of times the LLM has been called
    llm_calls: int

"""
This invokes the model with tools
Giving the model a system prompt
It then adds on the system message to the list of messages
It then adds 1 to the llm call number
"""
def llm_call(state: dict):
    """
    LLM decides whether to call a tool or not
    """

    return {
        "messages": [
            model_with_tools.invoke (
                [
                    SystemMessage(
                        content="You are a helpful assistant tasked with performing arithmetic on a set of inputs."
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }

def tool_node(state: dict):
    """
    Performs the tool call
    """

    result=[]
    """
    State["messages"][-1] is the last message in the history
    tool_calls is a list parameter inside an AIMessage
    """
    for tool_call in state["messages"][-1].tool_calls:
        # The name parameter is the list tool_calls inside an AI message
        tool = tool_by_name[tool_call["name"]]
        # Invokes the tool by its name with args received by the AI message request
        observation = tool.invoke(tool_call["args"])

        # The result of the tool call
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))

    return {"messages": result}

# Literal means that these are the only two states the function can return
def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """
    Decide if we should continue the loop or stop based upon whether the LLM made a tool call
    """

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END

# -------------------------- Actual graph ----------------------------------- 
agent_builder = StateGraph(MessagesState)

# Add nodes
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

# Add edges to connect nodes
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
agent_builder.add_edge("tool_node", "llm_call")

# Compile the agent
agent = agent_builder.compile()

# Show the agent
from IPython.display import Image, display
display(Image(agent.get_graph(xray=True).draw_mermaid_png()))

# Invoke
from langchain.messages import HumanMessage

messages = [HumanMessage(content="Add 6 and 7.")]
messages = agent.invoke({"messages": messages})

for m in messages["messages"]:
    m.pretty_print()