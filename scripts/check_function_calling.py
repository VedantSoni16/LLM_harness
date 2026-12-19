"""Live check of the whole LLM layer: ONE real API call with ONE dummy tool.

Run from the repo root:   python -m scripts.check_function_calling
Verifies: the model name works, function calling returns a parsed tool call, provider token usage is
non-zero, and the daily ledger goes up by exactly one. Never prints the API key.
"""

from src.harness.llm import UsageLedger, make_gemini_client, user_message

ADD_TOOL = {
    "name": "add_numbers",
    "description": "Add two integers and return the sum.",
    "input_schema": {
        "type": "object",
        "properties": {
            "a": {"type": "integer", "description": "first number"},
            "b": {"type": "integer", "description": "second number"},
        },
        "required": ["a", "b"],
    },
}


def main() -> None:
    client = make_gemini_client()
    before = client.ledger.count_today()
    resp = client.generate(
        "You are a calculator assistant. Always use the provided tool for arithmetic.",
        [user_message("What is 17 plus 25? Use the tool.")],
        [ADD_TOOL],
    )
    after = client.ledger.count_today()

    print("model          :", client.model_name)
    print("tool calls     :", [(c.name, c.args) for c in resp.tool_calls])
    print("text           :", repr(resp.text))
    print("usage          :", resp.usage, "total =", resp.usage.total)
    print("finish reason  :", resp.finish_reason)
    print(f"ledger today   : {before} -> {after} (limit {client.ledger.rpd_limit})")

    assert resp.tool_calls and resp.tool_calls[0].name == "add_numbers", "model did not call the tool"
    assert resp.usage.input_tokens > 0, "provider reported no input tokens"
    assert after - before == 1, "ledger should increase by exactly one"
    print("OK: function calling, usage reporting and ledger all work.")


if __name__ == "__main__":
    main()