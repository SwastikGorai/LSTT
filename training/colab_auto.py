"""Automate the Colab LoRA pilot through the local colab-mcp stdio server.

P1 scope: starts colab-mcp, opens/waits for the browser Colab connection, runs the existing
notebook steps (preflight -> bundle setup -> base BF16 baseline -> LoRA -> merge/convert ->
eval/compare -> results zip/download) and logs outputs. The data bundle is still uploaded to
Colab manually (``/content/<bundle name>``) because colab-mcp has no file-transfer tool.
"""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE = ROOT / "data" / "colab" / "lstt-colab-bundle.zip"
DEFAULT_MCP_CMD = ["uvx", "git+https://github.com/googlecolab/colab-mcp"]
PROTOCOL_VERSION = "2025-06-18"
BASE_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
REVISION = "f99c59783033a47d6258fc658ed64b6e5be9c2de"


class McpError(RuntimeError):
    pass


class CellFailed(RuntimeError):
    def __init__(self, step: str, text: str):
        super().__init__(f"Colab cell failed at {step}:\n{text}")
        self.step = step
        self.text = text


class McpStdioClient:
    """Minimal newline-delimited JSON-RPC MCP client over stdin/stdout of a local server."""

    def __init__(self, command: list[str], *, env: dict | None = None):
        self._next_id = 1
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._stderr: list[str] = []
        self.server_info: dict = {}
        self.protocol_version = ""
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        threading.Thread(target=self._read_stdout, daemon=True, name="colab-mcp-stdout").start()
        threading.Thread(target=self._read_stderr, daemon=True, name="colab-mcp-stderr").start()

    def _read_stdout(self) -> None:
        assert self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._queue.put(json.loads(line))
                except json.JSONDecodeError:
                    self._queue.put({"_raw": line})
        finally:
            self._queue.put(None)

    def _read_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            for line in self._proc.stderr:
                self._stderr.append(line.rstrip())
                if len(self._stderr) > 200:
                    self._stderr.pop(0)
        finally:
            pass

    def stderr_tail(self, lines: int = 20) -> str:
        return "\n".join(self._stderr[-lines:])

    def _send(self, message: dict) -> None:
        if self._proc.stdin is None:
            raise McpError("MCP server stdin is closed")
        try:
            self._proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            raise McpError(f"MCP server write failed: {exc}\n{self.stderr_tail()}") from exc

    def _request(self, method: str, params: dict | None = None, *, timeout: float = 60.0) -> dict:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpError(f"MCP request {method} timed out after {timeout:.0f}s\n{self.stderr_tail()}")
            try:
                message = self._queue.get(timeout=remaining)
            except queue.Empty:
                raise McpError(f"MCP request {method} timed out after {timeout:.0f}s\n{self.stderr_tail()}") from None
            if message is None:
                raise McpError(f"MCP server exited (rc={self._proc.poll()})\n{self.stderr_tail()}")
            if "id" in message and "method" not in message:
                if message["id"] != rid:
                    continue  # ignore stale replies
                if "error" in message:
                    error = message["error"]
                    raise McpError(f"MCP {method} failed: {error}")
                return message.get("result", {})
            if "id" in message and "method" in message:
                # Server -> client request; we declare no sampling/roots capabilities, so answer empty.
                self._send({"jsonrpc": "2.0", "id": message["id"], "result": {}})
                continue
            # notifications (e.g. notifications/tools/list_changed) are ignored; list_tools is polled.

    def initialize(self, timeout: float = 30.0) -> dict:
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "lstt-colab-auto", "version": "0.1.0"},
            },
            timeout=timeout,
        )
        self.server_info = result.get("serverInfo", {})
        self.protocol_version = result.get("protocolVersion", PROTOCOL_VERSION)
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result

    def list_tools(self, timeout: float = 30.0) -> list[dict]:
        result = self._request("tools/list", {}, timeout=timeout)
        return result.get("tools", [])

    def call_tool(self, name: str, arguments: dict | None = None, *, timeout: float = 600.0) -> dict:
        result = self._request("tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout)
        if result.get("isError"):
            raise McpError(f"MCP tool {name} error: {tool_payload(result)}")
        return result

    def close(self) -> None:
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2)
        for stream in (self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def tool_payload(result: dict):
    """Extract the JSON/text payload from an MCP tools/call result."""
    if isinstance(result, dict):
        if result.get("structuredContent") is not None:
            return result["structuredContent"]
        contents = result.get("content") or []
        texts = [item.get("text", "") for item in contents if isinstance(item, dict) and item.get("type") == "text"]
        if len(texts) == 1:
            try:
                return json.loads(texts[0])
            except json.JSONDecodeError:
                return texts[0]
        if texts:
            return "\n".join(texts)
    return result


def outputs_to_text(payload) -> tuple[str, bool]:
    """Return (plain text, is_error) from a run_code_cell payload."""
    if isinstance(payload, str):
        return payload, False
    if not isinstance(payload, dict):
        return json.dumps(payload, ensure_ascii=False), False
    outputs = payload.get("outputs", [])
    lines: list[str] = []
    failed = False
    if not isinstance(outputs, list):
        return json.dumps(payload, ensure_ascii=False), False
    for out in outputs:
        if not isinstance(out, dict):
            lines.append(str(out))
            continue
        kind = out.get("output_type")
        if kind == "stream":
            text = out.get("text", "")
            lines.append("".join(text) if isinstance(text, list) else str(text))
        elif kind in ("display_data", "execute_result"):
            data = out.get("data", {})
            text = data.get("text/plain", "") if isinstance(data, dict) else ""
            lines.append("".join(text) if isinstance(text, list) else str(text))
        elif kind == "error":
            failed = True
            lines.append(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}")
            traceback = out.get("traceback") or []
            if traceback:
                lines.append("\n".join(traceback))
    return "".join(lines).strip(), failed


@dataclass
class TrainConfig:
    tag: str = "pilot"
    bundle: str = str(DEFAULT_BUNDLE)
    bundle_name: str = "lstt-colab-bundle.zip"
    base_model: str = BASE_MODEL
    revision: str = REVISION
    eval_dtype: str = "bf16"
    train_dtype: str = "fp16"
    epochs: int = 5
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    grad_accum: int = 4
    lr: str = "1e-4"
    trigger_download: bool = True


def build_cells(cfg: TrainConfig) -> list[tuple[str, str]]:
    """Notebook cells (name, source) run in order by the orchestrator."""
    setup = f"""import pathlib, shutil, subprocess, sys, zipfile
ROOT = pathlib.Path("/content/lstt")
BUNDLE = pathlib.Path("/content/{cfg.bundle_name}")
if not BUNDLE.exists():
    raise SystemExit("MISSING_BUNDLE: upload {cfg.bundle_name} to /content/ first")
if ROOT.exists():
    shutil.rmtree(ROOT)
with zipfile.ZipFile(BUNDLE) as zf:
    zf.extractall(ROOT)
print("extracted:", sorted(p.name for p in ROOT.iterdir()))
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "training/requirements-training.txt")],
    check=True,
)
def run(*args):
    print("+", " ".join(map(str, args)), flush=True)
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, text=True, capture_output=True)
    print(r.stdout[-4000:], flush=True)
    if r.returncode != 0:
        print(r.stderr[-8000:], flush=True)
        raise RuntimeError(f"command failed rc={{r.returncode}}: {{args[0]}}")
print("python:", sys.version.split()[0])"""
    preflight = f"""import pathlib, torch
bundle = pathlib.Path("/content/{cfg.bundle_name}")
print("bundle:", bundle.exists(), bundle.stat().st_size if bundle.exists() else 0)
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
if not bundle.is_file():
    raise SystemExit("MISSING_BUNDLE: upload {cfg.bundle_name} to /content/")
if not torch.cuda.is_available():
    raise SystemExit("NO_GPU: Runtime -> Change runtime type -> T4 GPU, then rerun")"""
    config = (
        f"TAG = {cfg.tag!r}\n"
        f"BASE_MODEL = {cfg.base_model!r}\n"
        f"REVISION = {cfg.revision!r}\n"
        f"EVAL_DTYPE = {cfg.eval_dtype!r}\n"
        f"TRAIN_DTYPE = {cfg.train_dtype!r}\n"
        "RUN_DIR = ROOT / 'data' / 'runs' / TAG\n"
        "RUN_DIR.mkdir(parents=True, exist_ok=True)\n"
        "print('run dir:', RUN_DIR)"
    )
    baseline = (
        'run("bench/eval_model.py", "--model", BASE_MODEL, "--revision", REVISION, '
        '"--backend", "hf", "--dtype", EVAL_DTYPE, "--root", ROOT, "--tag", "base_hf_bf16", '
        '"--out", RUN_DIR / "eval_base_hf_bf16.json")\n'
        'run("bench/bench_model.py", "--model", BASE_MODEL, "--revision", REVISION, '
        '"--backend", "hf", "--dtype", EVAL_DTYPE, "--root", ROOT, "--tag", "base_hf_bf16", '
        '"--out", RUN_DIR / "timing_base_hf_bf16.json")'
    )
    train = (
        'run("training/train_lora.py", "--model", BASE_MODEL, "--revision", REVISION, '
        '"--data-dir", ROOT / "data/export", "--output-dir", RUN_DIR, '
        f'"--epochs", "{cfg.epochs}", "--rank", "{cfg.rank}", "--alpha", "{cfg.alpha}", '
        f'"--dropout", "{cfg.dropout}", "--grad-accum", "{cfg.grad_accum}", "--lr", "{cfg.lr}", '
        '"--dtype", TRAIN_DTYPE)'
    )
    merge = (
        'run("training/merge_export.py", "--base-model", BASE_MODEL, "--revision", REVISION, '
        '"--adapter", RUN_DIR / "best_adapter", "--out-dir", RUN_DIR, '
        '"--converter", ROOT / "third_party/convert-cohere_v2.py", "--repo-id", BASE_MODEL, '
        '"--name", "personal")'
    )
    evaluate = (
        'run("bench/eval_model.py", "--model", RUN_DIR / "personal-hf", "--backend", "hf", '
        '"--dtype", EVAL_DTYPE, "--root", ROOT, "--tag", "personal_hf_bf16", '
        '"--out", RUN_DIR / "eval_personal_hf_bf16.json")\n'
        'run("bench/bench_model.py", "--model", RUN_DIR / "personal-hf", "--backend", "hf", '
        '"--dtype", EVAL_DTYPE, "--root", ROOT, "--tag", "personal_hf_bf16", '
        '"--out", RUN_DIR / "timing_personal_hf_bf16.json")\n'
        'run("bench/compare_models.py", "--base", RUN_DIR / "eval_base_hf_bf16.json", '
        '"--candidate", RUN_DIR / "eval_personal_hf_bf16.json", '
        '"--base-timing", RUN_DIR / "timing_base_hf_bf16.json", '
        '"--candidate-timing", RUN_DIR / "timing_personal_hf_bf16.json", '
        '"--label-base", "base_hf_bf16", "--label-candidate", "personal_hf_bf16", '
        '"--out", RUN_DIR / "compare_base_hf_bf16_vs_personal_hf_bf16.md")'
    )
    download_lines = [
        "import zipfile",
        'bundle_out = pathlib.Path(f"/content/lstt-run-{TAG}.zip")',
        'keep = ["personal-BF16.gguf", "provenance.json", "metrics.jsonl", "eval_base_hf_bf16.json", '
        '"timing_base_hf_bf16.json", "eval_personal_hf_bf16.json", "timing_personal_hf_bf16.json", '
        '"compare_base_hf_bf16_vs_personal_hf_bf16.md", "compare_base_hf_bf16_vs_personal_hf_bf16.json"]',
        "with zipfile.ZipFile(bundle_out, 'w', zipfile.ZIP_DEFLATED) as zf:",
        "    for name in keep:",
        "        p = RUN_DIR / name",
        "        if p.is_file():",
        "            zf.write(p, name)",
        "    adapter = RUN_DIR / 'adapter'",
        "    if adapter.is_dir():",
        "        for p in adapter.rglob('*'):",
        "            if p.is_file():",
        "                zf.write(p, str(p.relative_to(RUN_DIR)).replace('\\\\', '/'))",
        "print(bundle_out, round(bundle_out.stat().st_size / 1e6, 1), 'MB')",
    ]
    if cfg.trigger_download:
        download_lines += [
            "try:",
            "    from google.colab import files",
            "    files.download(str(bundle_out))",
            "except Exception as exc:",
            "    print('download trigger failed; download', bundle_out, 'from Files pane:', exc)",
        ]
    return [
        ("preflight", preflight),
        ("setup", setup),
        ("config", config),
        ("base_bf16_baseline", baseline),
        ("train_lora", train),
        ("merge_convert", merge),
        ("eval_compare", evaluate),
        ("bundle_results", "\n".join(download_lines)),
    ]


def _payload_cell_id(payload) -> str:
    if isinstance(payload, str) and payload.strip():
        return payload.strip()
    if isinstance(payload, dict):
        for key in ("newCellId", "cellId", "id"):
            val = payload.get(key)
            if isinstance(val, str) and val:
                return val
    raise McpError(f"add_code_cell returned no cell id: {payload!r}")


def _payload_cells(payload) -> list[dict]:
    if isinstance(payload, dict):
        cells = payload.get("cells")
        if isinstance(cells, list):
            return cells
    if isinstance(payload, list):
        return payload
    raise McpError(f"unexpected get_cells payload: {payload!r}")


class ColabOrchestrator:
    def __init__(
        self,
        client: McpStdioClient,
        cfg: TrainConfig,
        *,
        connect_timeout: float = 120.0,
        cell_timeout: float = 1800.0,
        log=print,
    ):
        self.client = client
        self.cfg = cfg
        self.connect_timeout = connect_timeout
        self.cell_timeout = cell_timeout
        self.log = log
        self.steps: list[dict] = []

    def connect(self) -> None:
        tools = {t.get("name"): t for t in self.client.list_tools()}
        self.log(f"[colab-auto] server tools: {sorted(tools)}")
        if "open_colab_browser_connection" in tools:
            self.log("[colab-auto] opening Colab browser connection (keep the tab open)…")
            result = self.client.call_tool("open_colab_browser_connection", {}, timeout=self.connect_timeout)
            payload = tool_payload(result)
            connected = bool(payload.get("result", payload) if isinstance(payload, dict) else payload)
            if not connected:
                raise McpError(
                    "Colab browser did not connect (timeout or tab closed). Keep the opened Colab tab open and rerun."
                )
        deadline = time.monotonic() + 30.0
        while True:
            names = {t.get("name") for t in self.client.list_tools()}
            if {"add_code_cell", "run_code_cell"}.issubset(names):
                self.log(f"[colab-auto] connected; {len(names)} notebook tools available")
                return
            if time.monotonic() >= deadline:
                raise McpError(f"Colab notebook tools did not appear after connection: {sorted(names)}")
            time.sleep(1.0)

    def _run_cell(self, name: str, code: str) -> str:
        cells = _payload_cells(tool_payload(self.client.call_tool("get_cells", {}, timeout=60)))
        index = len(cells)
        added = tool_payload(
            self.client.call_tool("add_code_cell", {"cellIndex": index, "code": code, "language": "python"}, timeout=60)
        )
        cell_id = _payload_cell_id(added)
        self.log(f"[colab-auto] running {name} (cell {cell_id})…")
        result = self.client.call_tool("run_code_cell", {"cellId": cell_id}, timeout=self.cell_timeout)
        text, failed = outputs_to_text(tool_payload(result))
        self.steps.append({"name": name, "cell_id": cell_id, "ok": not failed, "output": text})
        if failed:
            raise CellFailed(name, text)
        return text

    def run(self) -> dict:
        self.connect()
        for name, code in build_cells(self.cfg):
            text = self._run_cell(name, code)
            if text:
                self.log(f"[colab-auto] --- {name} ---\n{text[-2000:]}")
        log_dir = ROOT / "data" / "runs" / self.cfg.tag / "colab_auto"
        log_dir.mkdir(parents=True, exist_ok=True)
        out = log_dir / f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}.json"
        report = {
            "schema": 1,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "config": asdict(self.cfg),
            "server_info": self.client.server_info,
            "steps": self.steps,
        }
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.log(f"[colab-auto] done; log: {out}")
        return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--bundle-name", default="lstt-colab-bundle.zip")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--eval-dtype", choices=("bf16", "fp16"), default="bf16")
    ap.add_argument("--train-dtype", choices=("fp16", "bf16"), default="fp16")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", default="1e-4")
    ap.add_argument("--no-download", action="store_true", help="skip files.download trigger")
    ap.add_argument("--connect-timeout", type=float, default=120.0)
    ap.add_argument("--cell-timeout", type=float, default=1800.0)
    ap.add_argument("--dry-run", action="store_true", help="print the planned cells without connecting")
    ap.add_argument("--list-tools", action="store_true", help="initialize MCP, print its tools, exit")
    ap.add_argument("--mcp-command", nargs="+", default=DEFAULT_MCP_CMD)
    args = ap.parse_args(argv)

    cfg = TrainConfig(
        tag=args.tag,
        bundle=args.bundle,
        bundle_name=args.bundle_name,
        base_model=args.base_model,
        revision=args.revision,
        eval_dtype=args.eval_dtype,
        train_dtype=args.train_dtype,
        epochs=args.epochs,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        grad_accum=args.grad_accum,
        lr=args.lr,
        trigger_download=not args.no_download,
    )
    if args.dry_run:
        for name, code in build_cells(cfg):
            print(f"=== {name} ({len(code)} chars) ===")
            print(code[:400] + ("…" if len(code) > 400 else ""))
        return 0

    if args.list_tools:
        client = McpStdioClient(args.mcp_command)
        try:
            client.initialize()
            print("server:", client.server_info, "protocol:", client.protocol_version)
            for tool in client.list_tools():
                print(" -", tool.get("name"))
        finally:
            client.close()
        return 0

    bundle = Path(cfg.bundle)
    if not bundle.is_file():
        print(f"error: missing bundle {bundle}; run: uv run python training\\make_colab_bundle.py", file=sys.stderr)
        return 1
    client = McpStdioClient(args.mcp_command)
    try:
        client.initialize()
        orchestrator = ColabOrchestrator(
            client,
            cfg,
            connect_timeout=args.connect_timeout,
            cell_timeout=args.cell_timeout,
        )
        orchestrator.run()
    except (McpError, CellFailed) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
