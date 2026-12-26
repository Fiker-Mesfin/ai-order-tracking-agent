# AI Order Tracking & Customer Support Triage Agent

A Python-based AI agent project using Google's Gemini API (`google-genai`) and manual function calling. It combines an interactive order-tracking agent, a multi-tool customer support triage agent, and a policy-grounded reply workflow.

## Features

### Week 1: Order Tracking Agent

- Look up orders using order IDs.
- Find customers using email addresses.
- Perform chained tool calls using previous results.
- Maintain conversation history and handle errors.

### Week 2: Customer Support Triage Agent

- Process 12 fictional support tickets from `tickets.json`.
- Classify tickets as `billing`, `shipping`, `bug`, or `other`.
- Use multiple tools:
  - `lookup_order_status(order_id)`
  - `classify_ticket_category(text)`
  - `check_refund_eligibility(order_id)`
- Support multiple function calls and multi-round execution.
- Enforce a five-round safety limit per ticket.
- Flag tickets for human review when the limit is reached.
- Log tool executions and generate draft replies.

### Week 3: Policy-grounded replies (RAG)

- Search five company policy documents in `policy_docs/` for refund, shipping, cancellation, escalation, and general-support rules.
- Split each document into overlapping word-based chunks and embed those chunks with Gemini.
- Cache vectors in the local, git-ignored `policy_cache.json`, keyed by a SHA-256 hash of the model, task type, and chunk text. Unchanged chunks reuse their cached vectors.
- Expose `search_policy_docs(query, top_k=3)` as a tool in the same manual tool-calling loop as the Week 2 order and triage tools. A deterministic guard also retrieves policies before a policy-related final reply if the model skips the tool.
- Include retrieved source references in policy replies. If no relevant policy evidence is found, the agent says it cannot confirm the rule.

**Note:** All data is fictional. The agent does not send messages, issue refunds, or modify orders.

## Technologies

- Python
- Google Gemini API (`google-genai`)
- python-dotenv

## Project Structure

```text
ai-order-tracking-agent/
├── tool_call_test.py
├── support_agent.py
├── test_safety_cap.py
├── test_policy_agent.py
├── policy_retriever.py
├── policy_docs/
│   ├── cancellation_policy.txt
│   ├── escalation_policy.txt
│   ├── general_support_policy.txt
│   ├── refund_policy.txt
│   └── shipping_policy.txt
├── tickets.json
├── requirements.txt
├── .env
├── .gitignore
├── policy_cache.json  # generated locally; not committed
└── README.md
```

## Setup

**1. Clone the repository**

```bash
git clone https://github.com/Fiker-Mesfin/ai-order-tracking-agent.git
cd ai-order-tracking-agent
```

**2. Create and activate a virtual environment**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```powershell
pip install -r requirements.txt
```

**4. Configure your API key**

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
```

Get your key from [Google AI Studio](https://aistudio.google.com/apikey).

Never commit your `.env` file.

## Run the Agents

**Week 1:**

```powershell
python tool_call_test.py
```

**Support triage and policy retrieval:**

```powershell
python support_agent.py
```

The first policy search embeds any new or changed chunks and creates `policy_cache.json`; subsequent runs reuse those embeddings. A Gemini API key is needed to embed new policy chunks and generate replies.

## Run Tests

```powershell
python test_safety_cap.py
python -m unittest test_policy_agent
```

The offline tests verify the safety limit, ticket classification, policy retrieval before replies on three refund tickets, honest handling of an uncovered policy, and embedding-cache reuse. They do not consume API quota.

## Learning Outcomes

- LLM function calling and tool schemas.
- Manual Python tool execution.
- Sequential and multi-round tool calling.
- Conversation history management.
- Safety limits and offline testing.
- Grounding LLM responses in order tools and retrieved policy evidence.

## Future Improvements

- Integrate a real order management API.
- Improve ticket classification.
- Add more support tools.
- Introduce a human review interface.

## Repository

[GitHub – AI Order Tracking & Customer Support Triage Agent](https://github.com/Fiker-Mesfin/ai-order-tracking-agent)
