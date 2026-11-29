import ollama
import time
from pathlib import Path

# My model
MODEL = "qwen3:8b"

# Get my prompt
system_prompt = Path("prompts/baselinePrompt.txt").read_text(
    encoding="utf-8"
)

personal_data = Path(
    "./data/starter_context.json"
).read_text(encoding="utf-8")

system_prompt += "\n\nUser information:\n" + personal_data

user_input = input("You: ")

# For the stats
start_time = time.perf_counter()

execution_time = time.perf_counter() - start_time

response = ollama.chat(
    model=MODEL,
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ],
    think=True,
    keep_alive=-1
)

print("\n--- THINKING ---")
print(response.message.thinking)

print("\n--- RESPONSE ---")
print(response.message.content)

print("\n--- STATISTICS ---")

print(f"Execution time: {execution_time:.2f}s")
print(f"Total duration: {response.total_duration / 1e9:.2f}s")
print(f"Model load time: {response.load_duration / 1e9:.2f}s")
print(f"Prompt processing time: {response.prompt_eval_duration / 1e9:.2f}s")
print(f"Generation time: {response.eval_duration / 1e9:.2f}s")
print(f"Input tokens: {response.prompt_eval_count}")
print(f"Generated tokens: {response.eval_count}")
print(f"Stop reason: {response.done_reason}")

tokens_per_second = response.eval_count / (response.eval_duration / 1e9)

print(f"Tokens per second: {tokens_per_second:.2f}")