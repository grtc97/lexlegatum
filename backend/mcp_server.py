"""MCP server (Model Context Protocol) for the legal checks in backend/legal_tools.py, over standard input and output.

Serves protocol 2026-07-28, where every request carries its own version, and the older versions that open with `initialize`.
Written without the MCP package, because only four small messages are needed. The log holds tool names and outcomes, never
the facts a caller sends.
"""
import json
import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Any, TextIO

from pydantic import BaseModel

from backend import legal_tools
from backend.corpus import Citation

logger = logging.getLogger(__name__)

MODERN_VERSIONS = ["2026-07-28"]
LEGACY_VERSIONS = ["2025-11-25", "2025-06-18"]
_META = "io.modelcontextprotocol/"
SERVER_INFO = {"name": "lexlegatum", "title": "LexLegatum legal checks", "version": "1.0.0"}
INSTRUCTIONS = (
    "Legal checks for a family in India settling a deceased person's bank deposits, loans and loan insurance. "
    "Tested rules decide every result; never change a conclusion, amount or date, and keep \"at least\". "
    "If a needed fact is not known, ask the family. Never guess it or fill it in, such as a religion or a list of heirs. "
    "In assumed, name every fact the family did not state. A tool refuses if one of them decides the answer: then ask, and do not answer yet. "
    "Until a tool has answered, do not explain the law, not even in general: only ask for the facts. "
    "If the family disagrees or someone disputes the Will, call the tool at once with what you know; it does not need the rest. "
    "If needs_human is true, stop and send the family to legal aid or an advocate. "
    "Results list facts_used: show all of them to the family in your reply, point out the ones marked assumed, and ask if any is wrong. "
    f"Cite only sources from the results. End every reply with this notice: \"{legal_tools.NOTICE}\" "
    "Do not send PAN, Aadhaar, account or policy numbers.")
MAX_LINE = 1_000_000
CALLS_PER_MINUTE = 120
CACHE_MS = 3_600_000

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, UNSUPPORTED_VERSION = -32700, -32600, -32601, -32602, -32022

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_human": {"type": "boolean", "description": "If true, stop and send the family to a person"},
        "stop": {"type": "string"},
        "findings": {"type": "array", "items": {
            "type": "object", "required": ["question", "conclusion", "next_step", "citation_ids"],
            "properties": {"question": {"type": "string"}, "conclusion": {"type": "string"}, "next_step": {"type": "string"},
                           "citation_ids": {"type": "array", "items": {"type": "string"}}}}},
        "note": {"type": "string"},
        "facts_used": {"type": "array", "items": {"type": "string"}, "description": "Show these to the family to confirm"},
        "confirm": {"type": "string"},
        "cited_sources": {"type": "array", "items": {"type": "object"}},
        "notice": {"type": "string"},
    },
    "required": ["needs_human", "findings", "cited_sources", "notice"],
}


class RpcError(Exception):
    """A protocol error to send back."""

    def __init__(self, code: int, message: str, data: dict | None = None) -> None:
        super().__init__(message)
        self.code, self.data = code, data


def _inline(node: Any, parts: dict) -> Any:
    """Replace links to shared parts with the parts themselves, because some clients do not follow links."""
    if isinstance(node, list):
        return [_inline(x, parts) for x in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        shared = parts[node["$ref"].rpartition("/")[2]]
        return _inline({**shared, **{k: v for k, v in node.items() if k != "$ref"}}, parts)
    # `title` is a label here only when it is text; it could also be the name of a field
    return {k: _inline(v, parts) for k, v in node.items() if k != "$defs" and not (k == "title" and isinstance(v, str))}


def input_schema(facts: type[BaseModel]) -> dict:
    """JSON schema of a tool's input."""
    schema = facts.model_json_schema()
    if issubclass(facts, legal_tools.FamilyFacts):
        schema["properties"]["assumed"]["items"]["enum"] = facts.names()
    return {k: v for k, v in _inline(schema, schema.get("$defs", {})).items() if k != "description"}


def list_tools() -> list[dict]:
    """The tools as MCP describes them. All of them only read."""
    return [{"name": name, "title": t.title, "description": t.description, "inputSchema": input_schema(t.facts),
             "outputSchema": OUTPUT_SCHEMA,
             "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}}
            for name, t in legal_tools.TOOLS.items()]


class McpServer:
    """Answers one message at a time. It keeps no facts between calls."""

    def __init__(self, corpus: dict[str, Citation], clock: Callable[[], float] = time.monotonic) -> None:
        self._corpus, self._clock, self._opened = corpus, clock, False
        self._recent: deque[float] = deque()

    # --- Tools ---

    def _too_many(self) -> bool:
        now = self._clock()
        while self._recent and now - self._recent[0] >= 60:
            self._recent.popleft()
        if len(self._recent) >= CALLS_PER_MINUTE:
            return True
        self._recent.append(now)
        return False

    def _call_tool(self, params: dict) -> dict:
        name, arguments = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or name not in legal_tools.TOOLS:
            raise RpcError(INVALID_PARAMS, "Unknown tool")
        if not isinstance(arguments, dict):
            raise RpcError(INVALID_PARAMS, "arguments must be an object")
        if self._too_many():
            return self._failed(name, "limit", f"Too many calls: at most {CALLS_PER_MINUTE} a minute. Wait and try again.")
        try:
            result = legal_tools.call(name, arguments, self._corpus)
        except legal_tools.BadInput as exc:
            return self._failed(name, "input", f"These facts cannot be used. {exc}.")
        except Exception as exc:  # one failed check must not end the server; the details could hold the caller's facts
            logger.error("Tool %s failed: %s", name, type(exc).__name__)
            return self._failed(name, "failure", "This check failed. Do not guess the answer; tell the family to ask a person.")
        logger.info("Tool %s: %s", name, "needs a human" if result["needs_human"] else "answered")
        return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}], "structuredContent": result, "isError": False}

    @staticmethod
    def _failed(name: str, why: str, words: str) -> dict:
        logger.info("Tool %s: refused (%s)", name, why)
        return {"content": [{"type": "text", "text": words}], "isError": True}

    # --- Protocol ---

    def _initialize(self, params: dict) -> dict:
        asked = params.get("protocolVersion")
        self._opened = True
        return {"protocolVersion": asked if asked in LEGACY_VERSIONS else LEGACY_VERSIONS[0], "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO, "instructions": INSTRUCTIONS}

    @staticmethod
    def _is_modern(params: dict) -> bool:
        """True for a request that carries its own protocol version; refuses versions this server does not speak."""
        meta = params.get("_meta")
        version = meta.get(f"{_META}protocolVersion") if isinstance(meta, dict) else None
        if version is None:
            return False
        if version not in MODERN_VERSIONS:
            raise RpcError(UNSUPPORTED_VERSION, "Unsupported protocol version",
                           {"supported": MODERN_VERSIONS, "requested": str(version)[:40]})
        if not isinstance(meta.get(f"{_META}clientCapabilities"), dict):
            raise RpcError(INVALID_PARAMS, f"_meta needs {_META}clientCapabilities")
        return True

    def _modern(self, method: str, params: dict) -> dict:
        done = {"resultType": "complete", "_meta": {f"{_META}serverInfo": SERVER_INFO}}
        cached = {"ttlMs": CACHE_MS, "cacheScope": "public"}
        if method == "server/discover":
            return {**done, "supportedVersions": MODERN_VERSIONS, "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS, **cached}
        if method == "tools/list":
            return {**done, "tools": list_tools(), **cached}
        if method == "tools/call":
            return {**done, **self._call_tool(params)}
        raise RpcError(METHOD_NOT_FOUND, "Method not found")

    def _legacy(self, method: str, params: dict) -> dict:
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method not in {"tools/list", "tools/call"}:
            raise RpcError(METHOD_NOT_FOUND, "Method not found")
        if not self._opened:
            raise RpcError(INVALID_PARAMS, f"Send initialize first, or put {_META}protocolVersion in _meta")
        return {"tools": list_tools()} if method == "tools/list" else self._call_tool(params)

    def handle(self, message: Any) -> dict | None:
        """The reply to one message, or None if it needs none."""
        if not isinstance(message, dict):
            return _error(None, INVALID_REQUEST, "One JSON object per line")
        if "method" not in message and ("result" in message or "error" in message):
            return None  # a reply; this server never asks for one
        number, method, params = message.get("id"), message.get("method"), message.get("params", {})
        known = isinstance(number, (str, int)) and not isinstance(number, bool)
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str) or ("id" in message and not known):
            return _error(number if known else None, INVALID_REQUEST, "Not a JSON-RPC 2.0 request")
        if "id" not in message:
            return None  # a notification, such as "initialized" or "cancelled"
        try:
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "params must be an object")
            run = self._modern if self._is_modern(params) else self._legacy
            return {"jsonrpc": "2.0", "id": number, "result": run(method, params)}
        except RpcError as exc:
            return _error(number, exc.code, str(exc), exc.data)

    def serve(self, source: TextIO, target: TextIO) -> None:
        """Read one message per line until the client closes the input."""
        logger.info("MCP server ready with %d tools", len(legal_tools.TOOLS))
        while line := source.readline(MAX_LINE + 1):
            if len(line) > MAX_LINE:
                while line and not line.endswith("\n"):  # skip the rest of the oversized message
                    line = source.readline(MAX_LINE)
                reply = _error(None, INVALID_REQUEST, "The message is too long")
            elif not line.strip():
                continue
            else:
                try:
                    reply = self.handle(json.loads(line))
                except (ValueError, RecursionError):
                    reply = _error(None, PARSE_ERROR, "Not valid JSON")
            if reply is not None:
                # ASCII only, so no character in a message can break the one-line rule or the client's encoding
                target.write(json.dumps(reply) + "\n")
                target.flush()
        logger.info("MCP server closed")


def _error(number: Any, code: int, words: str, data: dict | None = None) -> dict:
    return {"jsonrpc": "2.0", "id": number, "error": {"code": code, "message": words, **({"data": data} if data else {})}}
