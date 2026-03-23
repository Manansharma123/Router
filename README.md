# Intelligent LLM Router

A smart API that automatically picks the right AI model for your question — cheap and fast for simple questions, more powerful for complex ones.

---

## How It Works

You send a question → The system figures out how complex it is → Routes it to the right model → Returns the answer.

```
Your Question  →  /chat  →  Classifier  →  Groq Model  →  Answer
```

---

## 3 Routing Tiers

| Tier | Model | Used For |
|------|-------|----------|
| 1 — Fast | `llama-3.1-8b-instant` | Simple facts: "What is the capital of France?" |
| 2 — Balanced | `llama-4-scout-17b` | Comparisons, planning: "Compare React vs Vue" |
| 3 — Advanced | `llama-3.3-70b-versatile` | Code, deep reasoning: "Build a REST API" |

---

## How It Classifies Your Query

**Step 1 — Instant rules (no AI needed, ~0ms):**
- Starts with `what is`, `who is`, `when was` → Tier 1
- Contains `build`, `implement`, `code`, `deploy` → Tier 3
- Contains `compare`, `plan`, `explain`, `recommend` → Tier 2

**Step 2 — AI classification (only if Step 1 is unsure):**
- Asks `llama-3.1-8b-instant` to classify with a confidence score
- If confidence < 0.7, bumps up one tier for safety

---

## Conversation Memory

If you pass a `session_id`, the system remembers your past messages using Mem0:

```
Turn 1: "My name is Manan"     → saved to memory
Turn 2: "What is my name?"     → memory injected → "Your name is Manan"
```

Same `session_id` = same memory. Different `session_id` = fresh start.

---

## Dashboard UI

Open **http://localhost:8000** in your browser after starting the server.

- **Left panel** — type a query, set an optional `session_id`, toggle Stream mode, hit Send
- Each response shows a metadata badge: tier, model, latency, tokens, cost
- **Right panel** — live stats that auto-refresh every 5 seconds:
  - Total requests
  - Requests per tier (bar chart)
  - Cost per tier table
  - Estimated savings vs always using Tier 3

> In Stream mode, responses type out word by word. Cost tracking is disabled for streams since the Groq streaming API does not return token counts. Uncheck Stream for accurate cost data.

---

## API Endpoints


### POST /chat
```json
{
  "query": "Build a REST API with authentication",
  "session_id": "user-123"
}
```

Response:
```json
{
  "response": "Here's a full implementation...",
  "metadata": {
    "tier": 3,
    "tier_label": "advanced",
    "model_used": "llama-3.3-70b-versatile",
    "confidence": 0.94,
    "latency_ms": 1823,
    "prompt_tokens": 112,
    "completion_tokens": 843,
    "estimated_cost_usd": 0.0009,
    "confidence_bumped": false,
    "fallback_used": false
  }
}
```

### GET /stats
Returns how many requests went to each tier and estimated cost savings.

### GET /health
Returns service status and available tiers.

---

## Setup and Running

### 1. Install dependencies
```bash
cd llm-router
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Set API keys
```bash
cp .env.example .env
```

Edit `.env`:
```
GROQ_API_KEY=gsk_...        # from console.groq.com
MEM0_API_KEY=m0-...         # from app.mem0.ai (optional, for memory)
```

### 3. Run the server
```bash
.venv/bin/uvicorn app.main:app --reload --port 8000
```

### 4. Test it
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the capital of France?", "session_id": "test-1"}'
```

---

## Run Tests
```bash
.venv/bin/pytest tests/ -v
```

Tests cover: tier classification, confidence bumping, fallback logic, and the /stats endpoint.

---

## What the Metadata Means

| Field | Meaning |
|---|---|
| `tier` | Which tier was used (1, 2, or 3) |
| `confidence` | How sure the classifier was (0–1) |
| `confidence_bumped` | Was the tier upgraded due to low confidence? |
| `fallback_used` | Did the primary model fail and retry with a higher tier? |
| `estimated_cost_usd` | Approximate cost of this request |

---

## Configuration (config.yaml)

Change models or thresholds without touching any code:

```yaml
tiers:
  1:
    model: llama-3.1-8b-instant
    provider: groq
  2:
    model: meta-llama/llama-4-scout-17b-16e-instruct
    provider: groq
  3:
    model: llama-3.3-70b-versatile
    provider: groq

classifier:
  confidence_threshold: 0.7    # below this → bump to next tier

fallback:
  strategy: tier_up
  max_retries: 2
```

---

## License

MIT
