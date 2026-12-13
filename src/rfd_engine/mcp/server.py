"""Read-only stdio JSON-RPC 2.0 MCP server (`rfd-mcp`) with OWASP LLM01 shielding."""

from __future__ import annotations

import json
import re
import sys

from rfd_engine.sdk import RealtimeFeatureDecisionEngine

_CLOSING_TAG_RE = re.compile(r"</untrusted_data>", re.IGNORECASE)

TOOLS_SCHEMA: list[dict[str, object]] = [
    {
        "name": "rfd_circuit_status",
        "description": "Read-only inspection of DriftCircuitBreaker state and low-card metrics.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "rfd_verify_parity",
        "description": "Read-only online/offline skew parity verification.",
        "inputSchema": {
            "type": "object",
            "properties": {"min_samples": {"type": "integer", "minimum": 1}},
            "additionalProperties": False,
        },
    },
    {
        "name": "rfd_simulate_drift",
        "description": "Evaluate PSI/KS drift against baseline and report circuit state.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "rfd_explain_decision",
        "description": "Read-only lookup of a logged decision and Top-3 SHAP PT-BR reason codes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string"},
                "decision_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
]


def wrap_untrusted_data(payload: object) -> str:
    """Wrap external payload in <untrusted_data> escaping nested closing tags."""
    serialized = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    sanitized = _CLOSING_TAG_RE.sub("&lt;/untrusted_data&gt;", serialized)
    return f"<untrusted_data>\n{sanitized}\n</untrusted_data>"


def reject_nested_floats(value: object) -> None:
    """Recursively reject binary float values inside JSON-RPC arguments."""
    if isinstance(value, float):
        raise ValueError("Binary float values are forbidden in MCP arguments; use int or str.")
    if isinstance(value, dict):
        for v in value.values():
            reject_nested_floats(v)
    elif isinstance(value, list):
        for item in value:
            reject_nested_floats(item)


class RfdMcpServer:
    """Read-only JSON-RPC 2.0 MCP server delegating to RealtimeFeatureDecisionEngine."""

    def __init__(self, engine: RealtimeFeatureDecisionEngine | None = None) -> None:
        self._engine = engine or RealtimeFeatureDecisionEngine()

    def handle_request(self, request: dict[str, object]) -> dict[str, object]:
        """Process a single JSON-RPC 2.0 request and return response dictionary."""
        req_id = request.get("id")
        method = request.get("method")
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "rfd-mcp", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}
        if method == "tools/call":
            params = request.get("params")
            if not isinstance(params, dict):
                return _rpc_error(req_id, -32602, "Invalid params object.")
            return self._call_tool(req_id, params)
        return _rpc_error(req_id, -32601, f"Unsupported method: {method}")

    def _call_tool(self, req_id: object, params: dict[str, object]) -> dict[str, object]:
        name = str(params.get("name", ""))
        args = params.get("arguments", {})
        if not isinstance(args, dict):
            return _rpc_error(req_id, -32602, "Tool arguments must be a JSON object.")
        try:
            reject_nested_floats(args)
            payload = self._dispatch(name, args)
        except (ValueError, KeyError, LookupError) as exc:
            return _rpc_error(req_id, -32602, str(exc))

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": wrap_untrusted_data(payload)}],
            },
        }

    def _dispatch(self, name: str, args: dict[str, object]) -> dict[str, object]:
        if name == "rfd_circuit_status":
            if args:
                raise ValueError("rfd_circuit_status takes no arguments.")
            return self._engine.circuit_status()
        if name == "rfd_verify_parity":
            allowed = {"min_samples"}
            if not set(args).issubset(allowed):
                raise ValueError("Unexpected argument in rfd_verify_parity.")
            raw_min = args.get("min_samples", 200)
            if isinstance(raw_min, bool) or not isinstance(raw_min, int) or raw_min < 1:
                raise ValueError("min_samples must be a positive integer.")
            return self._engine.verify_parity(min_samples=raw_min)
        if name == "rfd_simulate_drift":
            if args:
                raise ValueError("rfd_simulate_drift takes no arguments.")
            return self._engine.simulate_drift()
        if name == "rfd_explain_decision":
            allowed = {"entity_id", "decision_id"}
            if not set(args).issubset(allowed) or not args:
                raise ValueError("Provide entity_id or decision_id for rfd_explain_decision.")
            ent = args.get("entity_id")
            dec = args.get("decision_id")
            return self._engine.explain_decision(
                entity_id=str(ent) if ent is not None else None,
                decision_id=str(dec) if dec is not None else None,
            )
        raise ValueError(f"Unknown read-only tool: {name}")


def _rpc_error(req_id: object, code: int, message: str) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def main() -> int:
    """Run read-only stdio JSON-RPC loop for rfd-mcp."""
    server = RfdMcpServer()
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            req = json.loads(stripped)
        except json.JSONDecodeError as exc:
            resp = _rpc_error(None, -32700, f"Parse error: {exc}")
        else:
            resp = (
                server.handle_request(req)
                if isinstance(req, dict)
                else _rpc_error(None, -32600, "Invalid Request")
            )
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0
