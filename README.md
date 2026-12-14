# AI Order Tracking Agent

A Python-based AI order tracking agent built with Google's Gemini API and function calling.

This project demonstrates how an LLM can interact with Python functions to retrieve information, execute tasks, and generate responses grounded in actual data.

## Features

- **Order lookup:** Retrieve order details using an order ID.
- **Customer lookup:** Find a customer's information using their email address.
- **Chained tool calling:** Use the result of one function call to determine and execute another function.
- **Error handling:** Handle unknown orders, unknown customers, and API errors.
- **Conversation history:** Maintain function requests and execution results across multiple tool-calling rounds.

## Technologies

- Python
- Google Gemini API (`google-genai`)
- python-dotenv

## How It Works

The application uses manual function calling.

1. The user submits a question.
2. Gemini decides whether a Python function is needed.
3. Gemini returns a function call with its name and arguments.
4. Python executes the requested function.
5. The execution result is sent back to Gemini.
6. Gemini can request another function using the previous result.
7. The process continues until Gemini generates a final response.

### Example: Chained Tool Calling

A user asks:

> Find the customer and their order status using sarah@example.com.

The agent performs the following steps:

1. Calls `lookup_customer("sarah@example.com")`.
2. Retrieves customer Sarah and order ID `A124`.
3. Calls `lookup_order_status("A124")`.
4. Retrieves the order status: `Processing`.
5. Generates a final natural-language response.

This demonstrates how multiple Python functions can work together through an LLM.

## Project Structure

```text
ai-order-tracking-agent/
├── tool_call_test.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

The `.env` file is local and must never be committed to GitHub.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Fiker-Mesfin/ai-order-tracking-agent.git
cd ai-order-tracking-agent
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Configure your API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

Never share or commit your API key.

### 6. Run the application

```powershell
python tool_call_test.py
```

Enter a question when prompted.

## Example Questions

```text
What is the status of order A123?

Who is the customer with email sarah@example.com?

Find the customer and their order status using sarah@example.com.
```

## Learning Outcomes

Through this project, I explored:

- LLM function calling and tool schemas.
- The difference between an LLM requesting a function and Python executing it.
- Manual tool execution and function responses.
- Conversation history management.
- Sequential tool calling and multi-step agent workflows.
- Grounding LLM responses in actual function results.

## Future Improvements

- Integrate a real order management API.
- Add more tools and customer operations.
- Explore function calling with other LLM providers.
