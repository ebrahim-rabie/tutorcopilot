from __future__ import annotations

import ast
import asyncio
import ipaddress
import os
import socket
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from pydantic import BaseModel, Field

_MAX_OUTPUT_CHARS = 16_384
_MAX_FETCH_BYTES = 2 * 1024 * 1024
_MAX_REDIRECTS = 5

_BLOCKED_PY_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "pathlib",
        "ctypes",
        "importlib",
        "multiprocessing",
        "signal",
        "pty",
        "fcntl",
        "winreg",
        "webbrowser",
        "ftplib",
        "smtplib",
        "telnetlib",
        "builtins",
        "io",
        "tempfile",
        "glob",
        "pickle",
        "marshal",
    }
)
_BLOCKED_PY_CALLS = frozenset({"open", "eval", "exec", "compile", "__import__", "breakpoint", "input"})
_BLOCKED_PY_ATTRS = frozenset(
    {
        "__subclasses__",
        "__builtins__",
        "__globals__",
        "__import__",
        "__loader__",
        "__spec__",
        "__code__",
        "__closure__",
        "__dict__",
    }
)


def _validate_python_code(code: str) -> str | None:
    """Reject obviously dangerous imports/calls before spawning Python."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _BLOCKED_PY_MODULES:
                    return f"Blocked import: '{root}' is not allowed in the sandbox"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in _BLOCKED_PY_MODULES:
                return f"Blocked import: '{root}' is not allowed in the sandbox"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_PY_CALLS:
                return f"Blocked call: '{node.func.id}()' is not allowed in the sandbox"
        elif isinstance(node, ast.Attribute) and node.attr in _BLOCKED_PY_ATTRS:
            return f"Blocked attribute access: '{node.attr}' is not allowed in the sandbox"
    return None


def _safe_python_env(tmp_dir: str) -> dict[str, str]:
    """Minimal OS environment without secrets (TC_*, OPENAI_*, etc.)."""
    env: dict[str, str] = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "TEMP": tmp_dir,
        "TMP": tmp_dir,
    }
    for key in ("SYSTEMROOT", "WINDIR", "PATHEXT", "LANG", "LC_ALL"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def _is_blocked_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _validate_public_url(url: str) -> str:
    """Validate URL scheme and reject loopback/private/link-local targets (SSRF guard)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme or 'none'}': only http/https allowed")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL must include a hostname")
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        raise ValueError(f"Blocked host: '{host}' is not a public address")

    # Direct IP literal check first (works even offline without DNS)
    try:
        if _is_blocked_ip(host):
            raise ValueError(f"Blocked IP address: '{host}' is not public")
        return parsed.geturl()
    except ValueError as exc:
        if "Blocked IP" in str(exc):
            raise

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host '{host}': {exc}") from exc
    if not infos:
        raise ValueError(f"Could not resolve host '{host}'")
    for _family, _type, _proto, _canon, sockaddr in infos:
        ip_str = sockaddr[0]
        if _is_blocked_ip(ip_str):
            raise ValueError(f"Blocked host '{host}': resolves to non-public IP {ip_str}")
    return parsed.geturl()


class ToolSchema(BaseModel):
    """JSON Schema for a tool, exposed to the LLM."""

    name: str
    description: str
    parameters: dict  # JSON Schema object
    required: list[str] = Field(default_factory=list)

    def to_openai_function(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": self.required,
                },
            },
        }


@dataclass
class ToolResult:
    success: bool
    data: Any = None
    error: str | None = None
    metadata: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "metadata": self.metadata,
            "latency_ms": round(self.latency_ms, 2),
        }


ToolFn = Callable[..., Awaitable[ToolResult]]


class BaseTool(ABC):
    """Abstract base for all tools. Subclasses implement `execute`."""

    name: str
    description: str
    parameters: dict
    required: list[str] = field(default_factory=list)

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
            required=self.required,
        )

    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult:
        pass

    def validate_args(self, args: dict) -> tuple[bool, str | None]:
        missing = [r for r in self.required if r not in args]
        if missing:
            return False, f"Missing required args: {missing}"
        return True, None


class ToolRegistry:
    """Registry of available tools, builds LLM function schemas."""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def all_schemas(self) -> list[dict]:
        return [t.schema.to_openai_function() for t in self._tools.values()]

    def list_names(self) -> list[str]:
        return list(self._tools.keys())


# ============================================================
# Built-in Tools
# ============================================================


class SearchKnowledgeTool(BaseTool):
    """Search the Phase 1 knowledge index."""

    name = "search_knowledge"
    description = "Search the AI engineering knowledge base for relevant information. Use for factual questions about RAG, agents, fine-tuning, evals, serving, prompting."
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "top_k": {"type": "integer", "description": "Number of results", "default": 4},
        },
    }
    required = ["query"]

    def __init__(self, index, use_rerank: bool = True):
        self.index = index
        self.use_rerank = use_rerank

    async def execute(self, query: str, top_k: int = 4, use_rerank: bool | None = None) -> ToolResult:
        start = time.monotonic()
        rerank_flag = self.use_rerank if use_rerank is None else use_rerank
        results = self.index.hybrid_search(query, top_k=top_k * 3)
        if rerank_flag:
            results = self.index.rerank(query, results, top_k=top_k)
        else:
            results = results[:top_k]
        latency = (time.monotonic() - start) * 1000
        return ToolResult(
            success=True,
            data=[r.to_dict() for r in results],
            metadata={"query": query, "use_rerank": rerank_flag},
            latency_ms=latency,
        )


class RunPythonTool(BaseTool):
    """Execute Python code in a sandboxed subprocess (timeout, no network)."""

    name = "run_python"
    description = "Run a short Python snippet to verify code, compute something, or test logic. No network, no filesystem writes. Timeout 10s."
    parameters = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python code to execute"},
        },
    }
    required = ["code"]

    async def execute(self, code: str) -> ToolResult:
        start = time.monotonic()
        violation = _validate_python_code(code)
        if violation:
            return ToolResult(
                success=False,
                error=violation,
                latency_ms=(time.monotonic() - start) * 1000,
            )

        proc = None
        try:
            with tempfile.TemporaryDirectory(prefix="tc_py_") as tmp_dir:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    "-c",
                    code,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=tmp_dir,
                    env=_safe_python_env(tmp_dir),
                )
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=10.0)
            stdout = stdout_b.decode("utf-8", errors="replace")[:_MAX_OUTPUT_CHARS]
            stderr = stderr_b.decode("utf-8", errors="replace")[:_MAX_OUTPUT_CHARS]
            latency = (time.monotonic() - start) * 1000
            if proc.returncode == 0:
                return ToolResult(
                    success=True,
                    data={"stdout": stdout, "stderr": stderr},
                    latency_ms=latency,
                )
            return ToolResult(
                success=False,
                error=stderr or f"Exit code {proc.returncode}",
                data={"stdout": stdout},
                latency_ms=latency,
            )
        except TimeoutError:
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
            return ToolResult(
                success=False,
                error="Execution timed out (10s)",
                latency_ms=(time.monotonic() - start) * 1000,
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )


class FetchURLTool(BaseTool):
    """Fetch and extract text from a URL."""

    name = "fetch_url"
    description = "Fetch a web page and return extracted text content. Useful for reading documentation, articles, or API references."
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL to fetch"},
            "max_chars": {"type": "integer", "description": "Max chars to return", "default": 8000},
        },
    }
    required = ["url"]

    async def execute(self, url: str, max_chars: int = 8000) -> ToolResult:
        import httpx
        from bs4 import BeautifulSoup

        start = time.monotonic()
        try:
            current_url = await asyncio.to_thread(_validate_public_url, url)
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as client:
                resp = None
                for _ in range(_MAX_REDIRECTS + 1):
                    resp = await client.get(current_url)
                    if resp.is_redirect and resp.headers.get("location"):
                        next_url = urljoin(current_url, resp.headers["location"])
                        current_url = await asyncio.to_thread(_validate_public_url, next_url)
                        continue
                    break
                else:
                    raise ValueError("Too many redirects")
                assert resp is not None
                resp.raise_for_status()
                raw_bytes = resp.content[:_MAX_FETCH_BYTES]
            html = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")
            soup = BeautifulSoup(html, "html.parser")
            # Remove scripts/styles
            for tag in soup(["script", "style", "nav", "footer", "aside"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            if len(text) > max_chars:
                text = text[:max_chars] + f"\n... [truncated to {max_chars} chars]"
            latency = (time.monotonic() - start) * 1000
            return ToolResult(
                success=True,
                data={"url": current_url, "text": text, "length": len(text)},
                latency_ms=latency,
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )


class SaveNoteTool(BaseTool):
    """Save a note to the user's knowledge base (markdown file + live index)."""

    name = "save_note"
    description = (
        "Save a note or fact to your personal knowledge base. Creates/updates a markdown file and indexes it for future search."
    )
    parameters = {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Note title"},
            "content": {"type": "string", "description": "Note content (markdown)"},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tags"},
        },
    }
    required = ["title", "content"]

    def __init__(self, notes_dir: str | Path = "data/notes", index=None):
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.index = index

    async def execute(self, title: str, content: str, tags: list[str] | None = None) -> ToolResult:
        import datetime

        start = time.monotonic()
        try:
            safe_title = (
                "".join(c for c in title if c.isalnum() or c in " -_")
                .strip()
                .replace(" ", "_")[:80]
                or "note"
            )
            date_str = datetime.datetime.now().strftime("%Y-%m-%d")
            filename = f"{date_str}_{safe_title}.md"
            base = self.notes_dir.resolve()
            path = (base / filename).resolve()
            if path.parent != base:
                raise ValueError("Invalid note title path")
            tag_line = f"tags: [{', '.join(tags)}]\n" if tags else ""
            md = f"""---
title: {title}
date: {date_str}
{tag_line}---
# {title}

{content}
"""
            path.write_text(md, encoding="utf-8")
            indexed_chunks = 0
            if self.index is not None and hasattr(self.index, "append_document"):
                indexed_chunks = self.index.append_document(f"notes/{filename}", md)
            latency = (time.monotonic() - start) * 1000
            return ToolResult(
                success=True,
                data={
                    "path": str(path),
                    "title": title,
                    "indexed_chunks": indexed_chunks,
                },
                latency_ms=latency,
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )


class QuizMeTool(BaseTool):
    """Generate a grounded quiz question from the user's weak areas and knowledge base."""

    name = "quiz_me"
    description = "Generate a grounded quiz question to test knowledge on a weak topic. Returns a question, expected rubric, and source citations."
    parameters = {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "Topic to quiz on (optional, picks weakest)",
            },
        },
    }
    required = []

    def __init__(self, memory, index=None, generator=None):
        self.memory = memory
        self.index = index
        self.generator = generator

    def _generate_llm_quiz(self, topic: str, chunks: list[dict]) -> dict | None:
        import json

        if self.generator is None or not getattr(self.generator, "available", lambda: False)():
            return None
        client = getattr(self.generator, "client", None)
        settings = getattr(self.generator, "settings", None)
        if client is None or settings is None:
            return None
        context = "\n\n".join(
            f"[{i + 1}] ({c['source']} / {c['section']}): {c['text']}"
            for i, c in enumerate(chunks)
        )
        prompt = (
            f"Create ONE concise conceptual quiz question about '{topic}' grounded ONLY in the "
            f"following knowledge base excerpts.\n\n{context}\n\n"
            'Return strict JSON: {"question": "...", "expected_answer": "...", "hint": "..."}'
        )
        try:
            resp = client.chat.completions.create(
                model=settings.llm_model,
                temperature=0.3,
                max_tokens=500,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": "You are an AI engineering tutor creating grounded concept-check questions.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            raw = (resp.choices[0].message.content or "").strip()
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("question") and parsed.get("expected_answer"):
                return {
                    "question": str(parsed["question"]),
                    "expected_answer": str(parsed["expected_answer"]),
                    "hint": str(parsed.get("hint") or ""),
                }
        except Exception:
            return None
        return None

    async def execute(self, topic: str | None = None) -> ToolResult:
        start = time.monotonic()
        try:
            if topic is None:
                topic = self.memory.get_weakest_topic()
                if not topic:
                    return ToolResult(
                        success=False,
                        error="No weak topics tracked yet. Ask some questions first!",
                        latency_ms=(time.monotonic() - start) * 1000,
                    )

            chunks: list[dict] = []
            if self.index is not None and getattr(self.index, "ready", False):
                results = self.index.hybrid_search(topic, top_k=3)
                chunks = [r.to_dict() for r in results]

            quiz = await asyncio.to_thread(self._generate_llm_quiz, topic, chunks) if chunks else None
            if quiz is None:
                if chunks:
                    top = chunks[0]
                    section = top.get("section") or topic
                    excerpt = str(top.get("text") or "").strip()[:320]
                    quiz = {
                        "question": (
                            f"In the context of {topic} ({section}), how does this mechanism work "
                            "and what trade-offs or key parameters matter most?"
                        ),
                        "expected_answer": f"Grounded reference [{top.get('source', '')}]: {excerpt}",
                        "hint": f"Focus on the concepts covered under '{section}'.",
                    }
                else:
                    quiz = {
                        "question": f"Explain the key concepts of {topic} in your own words.",
                        "expected_answer": f"Answer should cover key concepts from the knowledge base about {topic}.",
                        "hint": f"Think about definition, trade-offs, and practical usage of {topic}.",
                    }

            sources = [
                {"index": i + 1, "source": c.get("source", ""), "section": c.get("section", "")}
                for i, c in enumerate(chunks)
            ]
            latency = (time.monotonic() - start) * 1000
            return ToolResult(
                success=True,
                data={
                    "topic": topic,
                    "question": quiz["question"],
                    "expected_answer": quiz["expected_answer"],
                    "hint": quiz["hint"],
                    "sources": sources,
                },
                latency_ms=latency,
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )


# ============================================================
# Registry builder
# ============================================================


def build_tool_registry(
    index,
    memory,
    use_rerank: bool = True,
    generator=None,
    notes_dir: str | Path | None = None,
) -> ToolRegistry:
    """Create registry with all Phase 2/3 tools wired up."""
    reg = ToolRegistry()
    reg.register(SearchKnowledgeTool(index, use_rerank))
    reg.register(RunPythonTool())
    reg.register(FetchURLTool())
    reg.register(SaveNoteTool(notes_dir=notes_dir or "data/notes", index=index))
    reg.register(QuizMeTool(memory, index=index, generator=generator))
    return reg
