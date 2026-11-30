import time
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from tools import retrieve_personal_data


MODEL = "qwen3:8b"

checkpointer = InMemorySaver()

# Load system prompt
BASE_DIR = Path(__file__).resolve().parent

system_prompt = (
    BASE_DIR / "Prompts" / "baselinePrompt.txt"
).read_text(encoding="utf-8")


# Initialise LLM
llm = ChatOllama(
    model=MODEL,
    reasoning=True,
    keep_alive=-1
)

# Bind available tools
tools = [retrieve_personal_data]
llm_with_tools = llm.bind_tools(tools)


# LLM node
def llm_node(state: MessagesState):

    start_time = time.perf_counter()

    response = llm_with_tools.invoke([
        SystemMessage(content=system_prompt),
        *state["messages"]
    ])

    execution_time = time.perf_counter() - start_time

    # Store LLM execution time as metadata
    response.response_metadata["execution_time"] = execution_time

    return {"messages": [response]}


# Create graph
builder = StateGraph(MessagesState)

# Add nodes
builder.add_node("llm", llm_node)
builder.add_node("tools", ToolNode(tools))

# Add edges
builder.add_edge(START, "llm")

builder.add_conditional_edges(
    "llm",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)

builder.add_edge("tools", "llm")

# Compile graph
graph = builder.compile(checkpointer=checkpointer)


# Run personal assistant
if __name__ == "__main__":

    config = {
        "configurable": {"thread_id": "1"},
        "recursion_limit": 20
    }

    while True:

        user_input = input("\nYou: ")

        if user_input.lower() == "exit":
            break

        previous_message_count = len(
            graph.get_state(config).values.get("messages", [])
        )

        start_time = time.perf_counter()

        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config
        )

        execution_time = time.perf_counter() - start_time

        new_messages = result["messages"][previous_message_count:]

        # Initialise statistics
        llm_calls = 0
        retrieval_calls = 0

        total_input_tokens = 0
        total_output_tokens = 0

        total_llm_time = 0.0
        total_retrieval_time = 0.0

        total_load_time = 0.0
        total_prompt_time = 0.0
        total_generation_time = 0.0

        retrieved_record_ids = []
        retrieval_queries = []
        stop_reasons = []

    # Process all messages
    for message in new_messages:

        if message.type == "ai":

            llm_calls += 1

            # Collect token statistics
            usage = message.usage_metadata or {}

            total_input_tokens += usage.get("input_tokens", 0)
            total_output_tokens += usage.get("output_tokens", 0)

            # Collect timing statistics
            metadata = message.response_metadata

            total_llm_time += metadata.get("execution_time", 0)

            total_load_time += (
                metadata.get("load_duration", 0) / 1e9
            )

            total_prompt_time += (
                metadata.get("prompt_eval_duration", 0) / 1e9
            )

            total_generation_time += (
                metadata.get("eval_duration", 0) / 1e9
            )

            stop_reasons.append(
                metadata.get("done_reason", "unknown")
            )

            # Display thinking
            thinking = message.additional_kwargs.get(
                "reasoning_content", ""
            )

            if thinking:
                print("\n--- THINKING ---")
                print(thinking)

            # Display tool calls
            if message.tool_calls:
                print("\n--- TOOL CALLS ---")
                print(message.tool_calls)

            # Display response
            if message.content:
                print("\n--- RESPONSE ---")
                print(message.content)

        elif message.type == "tool":

            retrieval_calls += 1

            print("\n--- TOOL RESULT ---")
            print(message.content)

            # Collect retrieval statistics
            statistics = message.artifact or {}

            total_retrieval_time += statistics.get(
                "retrieval_time", 0
            )

            retrieved_record_ids.extend(
                statistics.get("record_ids", [])
            )

            retrieval_queries.append(
                statistics.get("query", "")
            )

    # Calculate record statistics
    total_records = len(retrieved_record_ids)

    unique_records = len(set(retrieved_record_ids))

    duplicate_records = total_records - unique_records

    # Print execution statistics
    print("\n--- EXECUTION STATISTICS ---")

    print(f"Overall execution time: {execution_time:.2f}s")
    print(f"LLM execution time: {total_llm_time:.2f}s")
    print(f"Retrieval execution time: {total_retrieval_time:.2f}s")

    print(f"Model load time: {total_load_time:.2f}s")
    print(f"Prompt processing time: {total_prompt_time:.2f}s")
    print(f"Generation time: {total_generation_time:.2f}s")

    # Print token statistics
    print("\n--- TOKEN STATISTICS ---")

    print(f"Input tokens: {total_input_tokens}")
    print(f"Output tokens: {total_output_tokens}")
    print(f"Total tokens: {total_input_tokens + total_output_tokens}")

    # Print retrieval statistics
    print("\n--- RETRIEVAL STATISTICS ---")

    print(f"LLM calls: {llm_calls}")
    print(f"Retrieval calls: {retrieval_calls}")

    print(f"Total records retrieved: {total_records}")
    print(f"Unique records retrieved: {unique_records}")
    print(f"Duplicate records retrieved: {duplicate_records}")

    print(f"Retrieved record IDs: {retrieved_record_ids}")
    print(f"Retrieval queries: {retrieval_queries}")

    print(f"Stop reasons: {stop_reasons}")