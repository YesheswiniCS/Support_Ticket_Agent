"""Tests for the deterministic, no-API-key workflow."""

import unittest
from unittest.mock import patch

from config import MAX_ATTEMPTS
from main import process_ticket


class TicketAgentTests(unittest.TestCase):
    @patch("nodes.groq_chat", return_value=None)
    def test_happy_path_is_approved_on_first_attempt(self, _groq_chat):
        result = process_ticket("I was charged twice for my subscription.", "TEST-HAPPY")
        self.assertTrue(result["approved"])
        self.assertEqual(result["status"], "approved")
        self.assertEqual(result["attempts"], 1)

    @patch("nodes.groq_chat")
    def test_retry_once_then_pass(self, groq_chat):
        groq_chat.side_effect = [
            "This reply omits the ticket ID and is too short.",
            "For ticket TEST-RETRY, please review your billing and payment history in Account > Billing. Thanks for contacting support.",
        ]
        result = process_ticket("I was charged twice for my subscription.", "TEST-RETRY")
        self.assertEqual(result["attempts"], 2)
        self.assertTrue(result["approved"])
        self.assertEqual(result["status"], "approved")
        self.assertEqual(groq_chat.call_count, 2)
        self.assertEqual(sum(item["action"] == "verify_reply" for item in result["audit_log"]), 2)

    @patch("nodes.groq_chat")
    def test_ambiguous_ticket_escalates_after_bounded_failed_attempts(self, groq_chat):
        groq_chat.return_value = "I cannot safely answer this request."
        result = process_ticket("I need advice about a sensitive account decision.", "TEST-ESCALATE")
        self.assertFalse(result["approved"])
        self.assertEqual(result["status"], "escalated")
        self.assertEqual(result["attempts"], MAX_ATTEMPTS)
        self.assertLessEqual(result["attempts"], MAX_ATTEMPTS)
        escalation_entries = [entry for entry in result["audit_log"] if entry["action"] == "escalate_ticket"]
        self.assertEqual(len(escalation_entries), 1)
        self.assertIn(f"after {MAX_ATTEMPTS} drafting attempt(s)", escalation_entries[0]["detail"])
        self.assertTrue(escalation_entries[0]["timestamp"])

    @patch("nodes.groq_chat", return_value=None)
    def test_billing_ticket_is_classified_and_approved(self, _groq_chat):
        result = process_ticket("I was charged twice for my subscription. Can you check?", "TEST-BILLING")
        self.assertEqual(result["category"], "billing")
        self.assertEqual(result["status"], "approved")
        self.assertIn("TEST-BILLING", result["draft_reply"])
        self.assertTrue(result["retrieved_docs"])

    @patch("nodes.groq_chat", return_value=None)
    def test_access_ticket_uses_safe_guidance(self, _groq_chat):
        result = process_ticket("I cannot log in and need a password reset.", "TEST-ACCESS")
        self.assertEqual(result["category"], "access")
        self.assertIn("do not share", result["draft_reply"].lower())
        self.assertTrue(result["approved"])

    @patch("nodes.groq_chat", return_value=None)
    def test_bug_ticket_is_prioritized(self, _groq_chat):
        result = process_ticket("Urgent: the app crashes and I cannot work.", "TEST-BUG")
        self.assertEqual(result["category"], "bug")
        self.assertEqual(result["priority"], "high")
        self.assertEqual(result["status"], "approved")


if __name__ == "__main__":
    unittest.main()
