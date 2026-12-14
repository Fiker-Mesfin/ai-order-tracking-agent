
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found")

client = genai.Client(api_key=api_key)

# Sample order database
orders = {
    "A123": {"customer": "John", "status": "Shipped"},
    "A124": {"customer": "Sarah", "status": "Processing"},
    "A125": {"customer": "Michael", "status": "Delivered"},
    "A126": {"customer": "Emma", "status": "Cancelled"},
    "A127": {"customer": "David", "status": "Pending"}
}

# Sample customer database
customers = {
    "john@example.com": {
        "customer": "John",
        "order_id": "A123"
    },
    "sarah@example.com": {
        "customer": "Sarah",
        "order_id": "A124"
    },
    "michael@example.com": {
        "customer": "Michael",
        "order_id": "A125"
    },
    "emma@example.com": {
        "customer": "Emma",
        "order_id": "A126"
    },
    "david@example.com": {
        "customer": "David",
        "order_id": "A127"
    }
}

# Python function 1
def lookup_order_status(order_id: str) -> dict:
    order = orders.get(order_id)

    if order is None:
        return {
            "error": "Order not found",
            "order_id": order_id
        }

    return {
        "order_id": order_id,
        "customer": order["customer"],
        "status": order["status"]
    }


# Python function 2
def lookup_customer(email: str) -> dict:
    customer_info = customers.get(email.lower().strip())

    if customer_info is None:
        return {
            "error": "Customer not found",
            "email": email
        }

    return {
        "email": email,
        "customer": customer_info["customer"],
        "order_id": customer_info["order_id"]
    }


# Tool declaration 1
function_declaration = types.FunctionDeclaration(
    name="lookup_order_status",
    description="Look up an order using its order ID and return its status.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The ID of the order, for example A123."
            }
        },
        "required": ["order_id"]
    }
)


# Tool declaration 2
customer_function_declaration = types.FunctionDeclaration(
    name="lookup_customer",
    description="Find a customer using their email address and return their order ID.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The customer's email address."
            }
        },
        "required": ["email"]
    }
)


# Register both functions as tools
tool = types.Tool(
    function_declarations=[
        function_declaration,
        customer_function_declaration
    ]
)


# Ask Gemini
user_question = input("Ask about your order: ").strip()

if not user_question:
    print("Please enter a question.")
    exit()

try:
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_question)]
        )
    ]
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            tools=[tool],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            )
        )
    )

except Exception as error:
    print(f"An error occurred while contacting Gemini: {error}")
    exit()


# Inspect Gemini's requested function call
print("Gemini's requested function call:")
print(response.function_calls)

# Keep handling function calls until Gemini gives a text answer
while response.function_calls:

    print("\nGemini's requested function call:")
    print(response.function_calls)

    # Save Gemini's function-call message in conversation history
    contents.append(response.candidates[0].content)

    for function_call in response.function_calls:

        # Execute the requested Python function
        if function_call.name == "lookup_order_status":

            order_id = function_call.args.get("order_id")

            if not isinstance(order_id, str) or not order_id.strip():
                print("Invalid or missing order ID.")
                exit()

            result = lookup_order_status(order_id.strip())

        elif function_call.name == "lookup_customer":

            email = function_call.args.get("email")

            if not isinstance(email, str) or not email.strip():
                print("Invalid or missing email address.")
                exit()

            result = lookup_customer(email)

        else:
            print("Gemini requested an unsupported function.")
            exit()

        print("\nPython function execution result:")
        print(result)

        # Send Python's result back to Gemini
        function_response_part = types.Part.from_function_response(
            name=function_call.name,
            response=result
        )

        function_response_content = types.Content(
            role="user",
            parts=[function_response_part]
        )

        contents.append(function_response_content)

    # Ask Gemini what to do next
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            tools=[tool],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            )
        )
    )

# No more function calls: Gemini has produced its final response
if response.text:
    print("\nGemini's final answer:")
    print(response.text)
else:
    print("\nGemini did not provide a text answer.")