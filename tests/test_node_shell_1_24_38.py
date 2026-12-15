"""v1.24.38: the server's "shell" tool runs on a node (it was sent as an
unknown tool name since the exec -> shell rename)."""
import asyncio

from syne.node import executor


def test_node_executor_accepts_shell_and_workdir(tmp_path):
    out, ok = asyncio.run(executor.execute_tool("r1", "shell", {"command": "pwd", "workdir": str(tmp_path)}))
    assert ok and str(tmp_path) in out
    out, ok = asyncio.run(executor.execute_tool("r2", "exec", {"command": "echo hi"}))
    assert ok and "hi" in out


def test_server_sends_exec_form():
    import inspect
    from syne.conversation import Conversation
    src = inspect.getsource(Conversation._execute_tool_on_node)
    assert 'wire_name = "exec"' in src and 'wire_args["cwd"] = wire_args["workdir"]' in src
    assert "request_tool(wire_name, wire_args" in src
