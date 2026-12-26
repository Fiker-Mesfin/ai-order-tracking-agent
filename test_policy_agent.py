"""Offline tests for policy retrieval, citations, and embedding-cache reuse."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import policy_retriever
from support_agent import load_tickets, run_agent


class FakeClient:
    def __init__(self, final_answer):
        self.final_answer = final_answer
        self.models = self
        self.final_request_contents = None

    def generate_content(self, **kwargs):
        config = kwargs["config"]
        if config.get("response_schema"):
            self.final_request_contents = kwargs["contents"]
            parts = [SimpleNamespace(
                text=json.dumps(self.final_answer),
                function_call=None,
            )]
        else:
            parts = []

        content = SimpleNamespace(parts=parts)
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=content)],
            text="",
        )


class PolicyToolCallingClient(FakeClient):
    def __init__(self, final_answer):
        super().__init__(final_answer)
        self.requested_policy_tool = False

    def generate_content(self, **kwargs):
        if (
            not kwargs["config"].get("response_schema")
            and not self.requested_policy_tool
        ):
            self.requested_policy_tool = True
            call = SimpleNamespace(
                name="search_policy_docs",
                args={"query": "refund window", "top_k": 3},
            )
            part = SimpleNamespace(function_call=call, text="")
            content = SimpleNamespace(parts=[part])
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=content)],
                text="",
            )

        return super().generate_content(**kwargs)


class PolicyAgentTests(unittest.TestCase):
    def test_refund_sample_tickets_retrieve_policy_before_final_reply(self):
        policy_chunk = {
            "source": "refund_policy.txt",
            "chunk_id": "refund_policy-1",
            "similarity": 0.81,
            "text": "Customers may request a refund within 14 calendar days.",
        }
        final_answer = {
            "category": "billing",
            "draft_reply": (
                "Refund requests can be made within 14 calendar days. "
                "[Source: refund_policy.txt, refund_policy-1]"
            ),
            "sources": ["refund_policy.txt (refund_policy-1)"],
        }
        tickets = {
            ticket["ticket_id"]: ticket
            for ticket in load_tickets()
        }

        with patch(
            "support_agent.retrieve_policy_docs",
            return_value=[policy_chunk],
        ) as retrieve:
            for expected_calls, ticket_id in enumerate(
                ("T002", "T006", "T012"),
                start=1,
            ):
                with self.subTest(ticket_id=ticket_id):
                    client = FakeClient(final_answer)
                    result = run_agent(
                        tickets[ticket_id],
                        gemini_client=client,
                    )

                    self.assertIn("search_policy_docs", result["tools_called"])
                    self.assertEqual(retrieve.call_count, expected_calls)
                    self.assertTrue(
                        any(
                            "REQUIRED POLICY RETRIEVAL RESULT" in str(item)
                            for item in client.final_request_contents
                        )
                    )
                    self.assertIn(
                        "[Source: refund_policy.txt, refund_policy-1]",
                        result["draft_reply"],
                    )
                    self.assertEqual(
                        result["draft_reply"].count(
                            "[Source: refund_policy.txt, refund_policy-1]"
                        ),
                        1,
                    )
                    self.assertIn(
                        "refund_policy.txt (refund_policy-1)",
                        result["sources"],
                    )

    def test_model_can_call_policy_search_tool(self):
        ticket = {
            "ticket_id": "REFUND",
            "subject": "Refund window",
            "body": "What is the refund window?",
            "customer_email": "customer@example.com",
            "order_id": "",
        }
        policy_chunk = {
            "source": "refund_policy.txt",
            "chunk_id": "refund_policy-1",
            "similarity": 0.81,
            "text": "Customers may request a refund within 14 calendar days.",
        }
        client = PolicyToolCallingClient({
            "category": "billing",
            "draft_reply": "Refund requests can be made within 14 days.",
            "sources": ["refund_policy.txt (refund_policy-1)"],
        })

        with patch(
            "support_agent.retrieve_policy_docs",
            return_value=[policy_chunk],
        ) as retrieve:
            result = run_agent(ticket, gemini_client=client)

        self.assertEqual(retrieve.call_count, 1)
        self.assertIn("search_policy_docs", result["tools_called"])
        self.assertTrue(
            any(
                "refund_policy.txt" in str(item)
                for item in client.final_request_contents
            )
        )

    def test_uncovered_policy_question_cannot_be_confirmed(self):
        ticket = {
            "ticket_id": "UNKNOWN",
            "subject": "International customs fees",
            "body": "Do you charge customs fees for international orders?",
            "customer_email": "customer@example.com",
            "order_id": "",
        }
        client = FakeClient({
            "category": "billing",
            "draft_reply": "The customs fee is $20.",
            "sources": [],
        })

        with patch("support_agent.retrieve_policy_docs", return_value=[]):
            result = run_agent(ticket, gemini_client=client)

        self.assertIn("search_policy_docs", result["tools_called"])
        self.assertIn("cannot confirm", result["draft_reply"].lower())
        self.assertNotIn("$20", result["draft_reply"])
        self.assertEqual(result["sources"], [])

    def test_embedding_cache_reuses_vectors_on_second_index_build(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            policy_dir = Path(temp_dir) / "policy_docs"
            policy_dir.mkdir()
            (policy_dir / "refund_policy.txt").write_text(
                "Refund requests are accepted within fourteen days.",
                encoding="utf-8",
            )
            cache_file = Path(temp_dir) / "policy_cache.json"

            with (
                patch.object(policy_retriever, "POLICY_DIR", policy_dir),
                patch.object(policy_retriever, "CACHE_FILE", cache_file),
                patch.object(
                    policy_retriever,
                    "generate_embedding",
                    return_value=[1.0, 0.0],
                ) as embed,
            ):
                first_index = policy_retriever.build_policy_index()
                second_index = policy_retriever.build_policy_index()

            self.assertEqual(embed.call_count, 1)
            self.assertEqual(first_index, second_index)


if __name__ == "__main__":
    unittest.main()
