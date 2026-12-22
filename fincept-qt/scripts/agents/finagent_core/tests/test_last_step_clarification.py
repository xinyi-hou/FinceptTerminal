"""Follow a user clarification to its consumer, independently of model output."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from finagent_core.agentic.runner import AgenticRunner


class ClarificationTest(unittest.TestCase):
    def run_with_reply(self, step_count):
        calls = []
        plan = {"name": "Report", "description": "Research", "steps": [
            {"id": f"s{i}", "name": f"Step {i}", "query": f"research {i}",
             "step_type": "agent", "dependencies": []}
            for i in range(step_count)
        ]}

        def run(agent, query, config):
            if "Create an execution plan" in query:
                text = json.dumps(plan)
            else:
                calls.append(query)
                text = ("Could you please clarify which ticker to research?" if len(calls) == 1
                        else "Completed the requested research. " * 30)
            return SimpleNamespace(content=text, status=SimpleNamespace(value="COMPLETED"), metrics={})

        with tempfile.TemporaryDirectory() as tmp, patch("finagent_core.core_agent.CoreAgent.run", run):
            db = str(Path(tmp) / "tasks.db")
            runner = AgenticRunner({}, db_path=db)
            start = runner.start_task("Value my largest holding.", {
                "model": {"provider": "openai", "model_id": "scripted", "api_key": "test"},
                "agentic": {"distill_skills": False},
            })
            self.assertTrue(start["paused_for_input"])
            tid = start["task_id"]
            runner.state_mgr.save_answer(tid, "NVDA")
            resume_index = len(calls)
            result = AgenticRunner({}, db_path=db).resume_task(tid)
            self.assertTrue(result["success"])
            self.assertEqual(runner.state_mgr.get_task(tid)["status"], "completed")
            return calls[resume_index:]

    def test_last_step_clarification_reaches_synthesis(self):
        calls = self.run_with_reply(1)
        self.assertIn("single comprehensive", calls[0])
        self.assertIn("NVDA", calls[0])

    def test_remaining_step_consumes_the_reply_once(self):
        calls = self.run_with_reply(2)
        self.assertIn("Original goal:", calls[0])
        self.assertIn("NVDA", calls[0])
        self.assertNotIn("NVDA", calls[-1])
