import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import colab_auto as ca  # noqa: E402

FAKE_SERVER = r"""
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def send_result(mid, payload):
    send({"jsonrpc": "2.0", "id": mid,
          "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}})

connected = False
cells = {}
counter = [0]
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-06-18",
             "capabilities": {"tools": {"listChanged": True}},
             "serverInfo": {"name": "FakeColab", "version": "0.1"}}})
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        tools = [{"name": "open_colab_browser_connection"}]
        if connected:
            tools += [{"name": n} for n in ("get_cells", "add_code_cell", "run_code_cell")]
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": tools}})
    elif method == "tools/call":
        params = msg.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        if name == "open_colab_browser_connection":
            connected = True
            send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
            send_result(mid, {"result": True})
        elif name == "get_cells":
            send_result(mid, {"cells": [{"id": cid} for cid in cells]})
        elif name == "add_code_cell":
            cid = "cell-" + str(counter[0])
            counter[0] += 1
            cells[cid] = args["code"]
            send_result(mid, {"newCellId": cid})
        elif name == "run_code_cell":
            code = cells[args["cellId"]]
            if "FAIL_ON" in code:
                out = [{"output_type": "error", "ename": "RuntimeError", "evalue": "boom",
                        "traceback": ["RuntimeError: boom"]}]
            else:
                out = [{"output_type": "stream", "name": "stdout",
                        "text": ["ran " + args["cellId"] + "\n"]}]
            send_result(mid, {"outputs": out})
        else:
            send_result(mid, {"isError": True, "error": "unknown tool"})
    else:
        if mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown"}})
"""


class ColabAutoTests(unittest.TestCase):
    def _client(self, td: str):
        script = Path(td) / "fake_mcp.py"
        script.write_text(FAKE_SERVER, encoding="utf-8")
        client = ca.McpStdioClient([sys.executable, str(script)])
        return client

    def test_build_cells(self):
        cfg = ca.TrainConfig(tag="t", epochs=3, rank=4, alpha=8, grad_accum=2, lr="2e-4")
        cells = ca.build_cells(cfg)
        self.assertEqual(
            [name for name, _ in cells],
            [
                "preflight",
                "setup",
                "config",
                "base_bf16_baseline",
                "train_lora",
                "merge_convert",
                "eval_compare",
                "bundle_results",
            ],
        )
        codes = dict(cells)
        self.assertIn("MISSING_BUNDLE", codes["preflight"])
        self.assertIn("NO_GPU", codes["preflight"])
        self.assertIn('"--epochs", "3"', codes["train_lora"])
        self.assertIn('"--rank", "4"', codes["train_lora"])
        self.assertIn('"--lr", "2e-4"', codes["train_lora"])
        self.assertIn("best_adapter", codes["merge_convert"])
        self.assertIn("files.download", codes["bundle_results"])
        no_dl = dict(ca.build_cells(ca.TrainConfig(trigger_download=False)))
        self.assertNotIn("files.download", no_dl["bundle_results"])

    def test_mcp_client_initialize_and_tool_change(self):
        with tempfile.TemporaryDirectory() as td:
            client = self._client(td)
            try:
                init = client.initialize()
                self.assertEqual(init["serverInfo"]["name"], "FakeColab")
                self.assertEqual([t["name"] for t in client.list_tools()], ["open_colab_browser_connection"])
                result = client.call_tool("open_colab_browser_connection", {})
                self.assertEqual(ca.tool_payload(result)["result"], True)
                names = [t["name"] for t in client.list_tools()]
                self.assertIn("add_code_cell", names)
                added = ca.tool_payload(
                    client.call_tool("add_code_cell", {"cellIndex": 0, "code": "print(1)", "language": "python"})
                )
                cell_id = added["newCellId"]
                ran = ca.tool_payload(client.call_tool("run_code_cell", {"cellId": cell_id}))
                text, failed = ca.outputs_to_text(ran)
                self.assertFalse(failed)
                self.assertIn(f"ran {cell_id}", text)
            finally:
                client.close()

    def test_orchestrator_runs_all_steps_and_logs(self):
        with tempfile.TemporaryDirectory() as td:
            client = self._client(td)
            try:
                client.initialize()
                cfg = ca.TrainConfig(tag="testtag", trigger_download=False)
                orch = ca.ColabOrchestrator(client, cfg, log=lambda *a: None)
                with mock.patch.object(ca, "ROOT", Path(td)):
                    report = orch.run()
                self.assertEqual(len(report["steps"]), 8)
                self.assertTrue(all(step["ok"] for step in report["steps"]))
                logs = list((Path(td) / "data" / "runs" / "testtag" / "colab_auto").glob("*.json"))
                self.assertEqual(len(logs), 1)
                saved = json.loads(logs[0].read_text(encoding="utf-8"))
                self.assertEqual(saved["config"]["tag"], "testtag")
            finally:
                client.close()

    def test_orchestrator_cell_failure(self):
        with tempfile.TemporaryDirectory() as td:
            client = self._client(td)
            try:
                client.initialize()
                orch = ca.ColabOrchestrator(client, ca.TrainConfig(tag="failtag"), log=lambda *a: None)
                orch.connect()
                with self.assertRaises(ca.CellFailed) as ctx:
                    orch._run_cell("bad", "# FAIL_ON")
                self.assertIn("RuntimeError: boom", str(ctx.exception))
                self.assertFalse(orch.steps[-1]["ok"])
            finally:
                client.close()

    def test_outputs_to_text(self):
        payload = {
            "outputs": [
                {"output_type": "stream", "name": "stdout", "text": ["hello\n", "world\n"]},
                {"output_type": "error", "ename": "ValueError", "evalue": "bad", "traceback": ["tb"]},
            ]
        }
        text, failed = ca.outputs_to_text(payload)
        self.assertTrue(failed)
        self.assertIn("hello\nworld", text)
        self.assertIn("ValueError: bad", text)


if __name__ == "__main__":
    unittest.main()
