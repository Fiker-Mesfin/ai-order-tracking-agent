"""Offline test: prove the agent stops after the configured number of tool rounds."""
from types import SimpleNamespace

from support_agent import classify_ticket_category, run_agent


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.models = self

    def generate_content(self, **kwargs):
        self.calls += 1
        # Keep proposing the same valid tool, even after it has returned results.
        if self.calls <= 4:
            call = SimpleNamespace(name="classify_ticket_category", args={"text": "hello"})
            part = SimpleNamespace(function_call=call, text="")
        else:
            part = SimpleNamespace(function_call=None, text='{"category":"other","draft_reply":"Done"}')
        content = SimpleNamespace(parts=[part])
        return SimpleNamespace(candidates=[SimpleNamespace(content=content)])


def test_safety_cap_stops_repeated_tool_calls():
    fake = FakeClient()
    ticket = {"ticket_id": "TEST", "subject": "Unclear", "body": "Please help.",
              "customer_email": "test@example.com", "order_id": ""}
    result = run_agent(ticket, max_tool_rounds=2, gemini_client=fake)

    assert result["safety_cap_hit"] is True
    assert result["tool_rounds"] == 2
    assert fake.calls == 3  # Third model response requests a forbidden extra round.
    assert len(result["tools_called"]) == 2
    print("PASS: safety cap stopped the agent after exactly 2 tool-call rounds.")


def test_mixed_refund_and_delivery_ticket_is_billing():
    text = "I need a refund because order A123 delivery is late."
    result = classify_ticket_category(text)
    assert result["category"] == "billing"
    print("PASS: mixed refund/delivery ticket is classified as billing.")


if __name__ == "__main__":
    test_safety_cap_stops_repeated_tool_calls()
    test_mixed_refund_and_delivery_ticket_is_billing()
