# <Agent ID> · <Agent name>

> One line: what this agent does and who it helps.

Built in the **Ziro.digital 20-Day Agent Internship**.

## Who uses it
<Who the users are and the problem they face today. Full detail in PROBLEM.md.>

## What it does
- <Thing 1>
- <Thing 2>
- <Thing 3>

## How it works
<Short explanation + the graph diagram from DESIGN.md.>

```
START -> agent -> (tool call?) -> approval -> tools -> agent -> END
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # add your model + key (optional: works offline without)
python scripts/generate_data.py --rows 200
python -m app.graph             # chat in the terminal
uvicorn app.api:app --reload    # or run the API on http://localhost:8000
```

## Channel webhook
Send channel messages to `/webhook` with the channel's sender ID and message.
The sender ID is used as the LangGraph thread ID, so the agent remembers each
sender's conversation independently:
```bash
curl -X POST http://localhost:8000/webhook \
  -H "Content-Type: application/json" \
  -d "{\"sender_id\":\"customer-123\",\"message\":\"Hello, I need a courier quote\"}"
```
Example response:
```json
{
  "reply": "Sure, please share the pickup and delivery pincodes, parcel weight, and dimensions.",
  "pending_action": null
}
```
An empty sender ID or message is rejected with HTTP 422. If a message triggers a
human approval, the webhook returns the approval request; further messages from
that sender receive HTTP 409 until approval is resolved. Pass the same sender ID
as `thread_id` to `/approve`:
```json
{"thread_id": "customer-123", "approve": true}
```

## Courier request details
For a quote or pickup booking, provide missing details in labeled form so the
graph can carry them across turns without guessing:
```text
Pickup pincode: 900008
Delivery pincode: 900008
Weight: 2 kg
Dimensions: 20 x 15 x 10 cm
COD amount: INR 1200
Sender name: Asha
Sender phone: 9876543210
Pickup address: 12 Industrial Estate
Pickup slot: 10:00-13:00
```
The graph asks for missing values before running shipment tools. Quotes are
verified only from the Python `calc_shipping_rate` tool; `search_rate_card` or
LLM text alone cannot produce a quote. A booking with COD above INR 50,000 or
actual shipment weight above 50 kg pauses for `/approve` with the same
`thread_id`; exactly 50 kg does not require approval. `/approve` rejection
resumes the graph into a terminal rejected state without creating a booking or
consuming slot capacity. WhatsApp notifications use the mock provider in
development. The built-in `OfflineLLM` is a basic lookup/message demo; use a
configured model or the scripted test LLM for courier workflows.
Pickup slots are read from active database slots with remaining capacity; the
seeded defaults are `10:00-13:00` and `14:00-18:00`. Capacity is checked again
atomically when a booking is created.

## Tests and evals
```bash
pytest -q
python evals/run_evals.py       # writes evals/report.md
```

## Deploy
```bash
docker compose up --build
```
Live demo: <link> · Demo video: <link>

## Repo map
| Path | What | Day |
|---|---|---|
| `PROBLEM.md` | Users, pain, user stories | 2 |
| `DATA_SCHEMA.md` | Tables, fields, sample rows | 3 |
| `scripts/generate_data.py`, `data/`, `DATA_CARD.md` | Synthetic data | 4 |
| `DESIGN.md` | Graph diagram, state, tools, approvals | 5 |
| `app/tools/` + `tests/` | Tools with tests | 6-7 |
| `app/prompts/`, `app/llm.py` | Prompts and model | 8 |
| `app/graph.py`, `app/state.py` | The agent graph | 9-11 |
| `app/api.py` | Channel / API | 12 |
| `EVALS.md`, `evals/` | Test conversations and pass rate | 14-15 |
| `Dockerfile`, `docker-compose.yml` | Deploy | 16 |
| `ADOPTION.md`, `config/client.yaml` | Adoption kit | 17 |

## Rules
- Never commit `.env`, API keys or real people's data.
- Risky actions (messages, payments) wait for a human "yes".
