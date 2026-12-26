from pathlib import Path
import pytest

from agent.task_mode import TaskModeError, TaskModeRunner


class FakeAssistant:
    def __init__(self, replies):
        self.replies = iter(replies)

    def ask(self, prompt, **kwargs):
        return {"reply": next(self.replies)}


def test_task_mode_writes_files_and_checks_python_syntax(tmp_path):
    fake = FakeAssistant([
        "1. Add a module. 2. Add a test.",
        '<file path="src/example.py">\ndef answer():\n    return 42\n</file>',
    ])
    result = TaskModeRunner(fake, tmp_path).run("Create a function returning 42")
    assert result["status"] == "completed"
    assert (tmp_path / "src/example.py").read_text().find("return 42") >= 0
    assert any(x["status"] == "syntax_ok" for x in result["files"])


def test_task_mode_rejects_path_traversal(tmp_path):
    fake = FakeAssistant(["plan", '<file path="../outside.py">print(1)</file>'])
    with pytest.raises(TaskModeError):
        TaskModeRunner(fake, tmp_path).run("write file")


def test_task_mode_requires_file_blocks(tmp_path):
    fake = FakeAssistant(["plan", "Here is the code: print(1)"])
    with pytest.raises(TaskModeError):
        TaskModeRunner(fake, tmp_path).run("write file")
