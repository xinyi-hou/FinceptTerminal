"""A plan's position must be independent of the task's checkpoint count."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from finagent_core.agentic.runner import AgenticRunner


def plan(*queries):
    steps = [{"id": f"s{i}", "name": q, "query": q, "step_type": "agent",
              "dependencies": []} for i, q in enumerate(queries)]
    return json.dumps({"name": "Research", "description": "Report", "steps": steps})


class ReplanResumeTest(unittest.TestCase):
    def test_resume_executes_the_remaining_corrected_step(self):
        executions = []

        def run(agent, query, config):
            if "Create an execution plan" in query:
                text = (plan("CHECK_TICKER", "BUILD_REPORT") if "[REPLAN]" in query
                        else plan("INITIAL_RESEARCH"))
            elif "single comprehensive" in query:
                text = "Summary"
            else:
                executions.append(query)
                text = [
                    "WAIT — the plan is wrong. We need different steps instead.",
                    "Which specific ticker do you mean? Could you please clarify the company?",
                    "Finished the report. " * 50,
                ][len(executions) - 1]
            return SimpleNamespace(content=text, metrics={}, status=SimpleNamespace(value="COMPLETED"))

        with tempfile.TemporaryDirectory() as tmp, patch("finagent_core.core_agent.CoreAgent.run", run):
            db = str(Path(tmp) / "tasks.db")
            runner = AgenticRunner({}, db_path=db)
            start = runner.start_task("Research my largest tech holding.", {
                "model": {"provider": "openai", "model_id": "scripted", "api_key": "test"},
                "agentic": {"distill_skills": False},
            })
            self.assertTrue(start["paused_for_input"])
            tid = start["task_id"]
            self.assertEqual(len(runner.state_mgr.get_task(tid)["steps"]), 2)
            runner.state_mgr.save_answer(tid, "NVDA")
            result = AgenticRunner({}, db_path=db).resume_task(tid)
            self.assertTrue(result["success"])
            self.assertEqual(runner.state_mgr.get_task(tid)["status"], "completed")
            self.assertEqual(len(executions), 3)
            self.assertIn("BUILD_REPORT", executions[-1])
            self.assertIn("NVDA", executions[-1])
            self.assertEqual(len(runner.state_mgr.get_task(tid)["steps"]), 3)
