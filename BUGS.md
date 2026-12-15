# Bugs fixed in `agent_utils.py`

Each bug was fixed in its own `Fix:` commit, together with a test that failed before the fix
and passes after it. The tests are in `tests/test_agent.py`.

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `parse_tool_call` | `Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}` raises `JSONDecodeError` | `text.find("}")` stops at the first `}`, which closes the nested `arguments` object, so only half the JSON is parsed | Parse from the first `{` with `json.JSONDecoder().raw_decode`, which reads exactly one complete object | Compared the code with the rule "reads the whole JSON object"; a test with nested arguments failed with the `JSONDecodeError` traceback |
| 2 | `trim_history` | The system message is dropped, so the agent loses its rules after trimming | `messages[-max_messages:]` keeps only the newest messages and ignores `messages[0]` | Return `messages[:1]` plus the newest `max_messages - 1` messages | Test with 10 messages and `max_messages=4` expected `S, m7, m8, m9` and got `m6, m7, m8, m9` |
| 3 | `should_stop` | `should_stop(2, 6, {"content": "Hi"})` raises `KeyError: 'tool_calls'` | `response["tool_calls"]` assumes the key always exists | Use `response.get("tool_calls")`, so a missing key counts as a final answer | The rule says "the key may be missing"; the test failed with a `KeyError` traceback |
| 4 | `should_stop` | Does not stop at step 6 of 6, allowing one extra model call | `step > max_steps` is off by one | `step >= max_steps` | The starter test `test_should_stop_at_max_steps` failed on the first GitHub Actions run |
| 5 | `is_repeated_call` | `get_order` for KTS1004 then KTS1013 is treated as a loop | Only the tool names are compared, not the arguments | Compare both `name` and `arguments` | Rule says "same tool name **and** the same arguments"; test with two different orders expected `False` and got `True` |
| 6 | `estimate_tokens` | `"abcde"` counts as 1 token instead of 2 | `len(text) // 4` rounds down | `(len(text) + 3) // 4` rounds up, and empty text is still 0 | Parametrised test over `""`, `"abcd"`, `"abcde"` and a sentence; `"abcde"` and the sentence were one too low |

`redact_phone` follows its rule (`9876543210` → `XXXXXX3210`, landline numbers untouched); a test
now pins that behaviour.
