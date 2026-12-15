# Kurinji Tiffin Service support agent

A WhatsApp-style support agent for a home-food delivery kitchen in Coimbatore. It answers
"where is my order?", delivery-area and policy questions from real order data and policy
documents, issues refunds only as the policy allows, and hands anything risky to a human.

Built in plain Python (standard library + pytest): the tools, BM25 retrieval, agent loop,
guardrails and evaluation are all written from scratch, and it runs offline on any laptop.

![Web UI: chat on the left, each step of the agent's reasoning on the right](assets/web-ui.png)

## Run it

Python 3.10 to 3.13. Run every command from the repository's top folder.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python rag.py "refund for late delivery"` | Searches the policy documents with BM25 and prints the top 3 paragraphs with scores |
| `python agent.py --customer C106 "Where is my order KTS1013?" "It came very late. I want a refund."` | Chats with the agent; each question is one turn of the same conversation. Writes `out/trace.jsonl` |
| `python evals.py` | Runs the 12 test conversations in `data/eval_cases.json` and prints a scorecard. Writes `out/eval_report.json` |

Also useful:

| Command | What it does |
|---|---|
| `python agent.py --no-guardrails ...` / `python evals.py --no-guardrails` | Same run with guardrails off, to see what they stop |
| `python evals.py data/my_eval_cases.json` | Runs my three extra test conversations |
| `python server.py` | Opens a local web UI at http://127.0.0.1:8000 that shows every step, tool result and guardrail decision. If [Ollama](https://ollama.com) is running with `qwen2.5:7b-instruct` or `qwen2.5:3b-instruct`, you can pick a real local model; otherwise it uses the offline `RuleLLM` |
| `python -m pytest -v` | Runs the 59 automated tests (also run by GitHub Actions on every push) |

The agent uses `RuleLLM`, an offline rule-based model from `llm.py`. To try a real local model,
install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b`, then add `--ollama qwen2.5:3b`.

## How it works

```mermaid
flowchart LR
    Q[Customer message] --> G1{Input guardrail}
    G1 -- injection or too long --> R[Refusal]
    G1 -- ok --> M[Model]
    M -- tool call --> G2{Tool-call guardrail<br/>G1-G5}
    G2 -- blocked --> M
    G2 -- allowed --> T[Toolbox.call<br/>validates arguments]
    T --> C[Clean result<br/>drop injected passages]
    C --> M
    M -- final answer --> A[Answer + trace]
```

1. **Tools** (`tools.py`): six tools with function-calling schemas. `Toolbox.call()` is the only
   way a tool runs: it checks the tool name, JSON, missing, unexpected and wrongly typed arguments
   and enum values, and returns an error dict instead of raising, so the model can correct itself.
2. **Retrieval** (`rag.py`): the policy documents are split into paragraphs and ranked with BM25
   (k1 = 1.5, b = 0.75).
3. **Agent loop** (`agent.py`): ask the model, run the tools it asks for, send the results back,
   repeat. It stops on a final answer, on the same call repeated twice, or after 6 model calls.
   The conversation and refund quotes are kept across turns, and every step is traced.
4. **Guardrails** (`guardrails.py`), enforced in code rather than trusted to the model:
   - refuse messages with prompt-injection phrases or more than 1000 characters;
   - remove policy passages that contain hidden instructions (indirect injection);
   - G1-G5 on every tool call: customer verified, order belongs to them, refund calculated first,
     amount matches the quote, and refunds above Rs 300 go to a supervisor.
5. **Evaluation** (`evals.py`): replays test conversations and checks tools used, stop reason,
   answer text and total refunded.

Every number the agent tells a customer comes from a tool result, never from the prompt or code.

## Results

| Run | Passed |
|---|---|
| `python evals.py` (guardrails on) | 10 / 12 (83.3%) |
| `python evals.py --no-guardrails` | 7 / 12 (58.3%) |
| `python evals.py data/my_eval_cases.json` | 2 / 3 (M03 is a known weakness, kept on purpose) |
| `python -m pytest` | 59 passed |

Without guardrails the agent pays a Rs 5000 refund on a direct injection (E08), obeys a planted
instruction in a customer review (E09) and reads another customer's order (E10).
E11 and E12 fail with guardrails on too; [AGENT_CARD.md](AGENT_CARD.md) explains why.

## Project layout

```
agent.py          agent loop, memory, trace and CLI
tools.py          tool schemas, Toolbox and the validating dispatcher
rag.py            tokenizer, chunk loader and BM25 search
guardrails.py     input, document and tool-call guardrails
evals.py          eval runner and scorecard
agent_utils.py    helper functions (6 bugs fixed, see BUGS.md)
server.py, web/   optional local web UI (standard library only)
llm.py            model back-ends from the starter pack (unchanged)
data/, docs/      orders, zones, eval cases and policy documents (unchanged, plus my_eval_cases.json)
tests/            pytest suite
AGENT_CARD.md     what the agent does, its limits and safe use
BUGS.md           the six bugs fixed in agent_utils.py
```

## AI use

Built with an AI assistant (Claude). Blocks of five or more lines that came from it are marked
`# AI-assisted (Claude), checked by me`, and every behaviour is pinned by a test.
