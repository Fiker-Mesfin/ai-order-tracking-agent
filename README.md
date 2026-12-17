# AI Order Tracking & Customer Support Triage Agent

A Python-based AI agent project using Google's Gemini API (`google-genai`) and manual function calling. Developed in two stages: an interactive order-tracking agent (Week 1) and a multi-tool customer support triage agent (Week 2).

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
├── tickets.json
├── requirements.txt
├── .env
├── .gitignore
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

**Week 2:**

```powershell
python support_agent.py
```

## Run Tests

```powershell
python test_safety_cap.py
```

The offline tests verify the safety limit and ticket classification using a fake Gemini client. They do not consume API quota.

## Learning Outcomes

- LLM function calling and tool schemas.
- Manual Python tool execution.
- Sequential and multi-round tool calling.
- Conversation history management.
- Safety limits and offline testing.
- Grounding LLM responses in tool results.

## Future Improvements

- Integrate a real order management API.
- Improve ticket classification.
- Add more support tools.
- Introduce a human review interface.

## Repository

[GitHub – AI Order Tracking & Customer Support Triage Agent](https://github.com/Fiker-Mesfin/ai-order-tracking-agent)
