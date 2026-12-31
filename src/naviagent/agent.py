"""Multimodal browser agent loop supporting Gemini (google-genai) and Groq (OpenAI-compatible)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

import httpx
from google import genai
from google.genai import types

from naviagent.browser import BrowserController
from naviagent.config import Settings
from naviagent.logger import RunLog, StepLogger
from naviagent.memory import FailureMemory
from naviagent.safety import SafetyGate

SYSTEM_PROMPT = """You are NaviAgent, a careful web-browsing assistant controlling a real Chromium browser via tools.
Follow these rules:
1. Start by opening the target URL with `open_page` and inspecting it with `read_page`.
2. Prefer passing the numeric `element_id` returned in `read_page`'s `interactive_elements` (or a CSS selector if needed).
3. After typing or selecting in search/filter fields, click the Search or Filter button if the page has one, then call `read_page` to verify results.
4. Never invent prices, names, or statuses—only report values you directly observed from `read_page` or the attached screenshot.
5. If a tool returns `approval_denied`, stop trying that action and report clearly to the user that the action was cancelled by the human approval gate.
6. When the task is complete, respond with a clear, concise final answer (no tool calls).
"""

_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "open_page",
        "description": "Navigate the browser to a URL.",
        "properties": {"url": {"type": "string", "description": "Full URL to open."}},
        "required": ["url"],
    },
    {
        "name": "read_page",
        "description": "Read the current page's visible text, numbered interactive elements, and viewport screenshot.",
        "properties": {},
        "required": [],
    },
    {
        "name": "click",
        "description": "Click an element using its numeric element_id from read_page, or a Playwright selector.",
        "properties": {
            "element_id": {"type": "integer", "description": "Numeric element id from read_page."},
            "selector": {"type": "string", "description": "Fallback Playwright selector."},
        },
        "required": [],
    },
    {
        "name": "type_text",
        "description": "Type text into an input or textarea element using element_id or selector.",
        "properties": {
            "element_id": {"type": "integer", "description": "Numeric element id from read_page."},
            "selector": {"type": "string", "description": "Fallback input selector."},
            "text": {"type": "string", "description": "Text to enter."},
        },
        "required": ["text"],
    },
    {
        "name": "select_option",
        "description": "Select an option in a <select> dropdown by value or visible label.",
        "properties": {
            "element_id": {"type": "integer", "description": "Numeric element id from read_page."},
            "selector": {"type": "string", "description": "Fallback select selector."},
            "value": {"type": "string", "description": "Option value or label."},
        },
        "required": ["value"],
    },
    {
        "name": "scroll",
        "description": "Scroll the page up or down.",
        "properties": {"direction": {"type": "string", "description": "'down' or 'up'."}},
        "required": ["direction"],
    },
    {
        "name": "go_back",
        "description": "Navigate back to the previous page.",
        "properties": {},
        "required": [],
    },
    {
        "name": "screenshot",
        "description": "Save a screenshot of the current page to disk.",
        "properties": {"filename": {"type": "string", "description": "Output filename."}},
        "required": [],
    },
]

_GEMINI_TYPE_MAP = {
    "string": types.Type.STRING,
    "integer": types.Type.INTEGER,
}


def _build_gemini_tools() -> types.Tool:
    decls = []
    for spec in _TOOL_SPECS:
        props = {
            k: types.Schema(type=_GEMINI_TYPE_MAP[v["type"]], description=v["description"])
            for k, v in spec["properties"].items()
        }
        decls.append(
            types.FunctionDeclaration(
                name=spec["name"],
                description=spec["description"],
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties=props,
                    required=spec["required"] or None,
                ),
            )
        )
    return types.Tool(function_declarations=decls)


def build_openai_tools() -> list[dict[str, Any]]:
    """Build OpenAI/Groq-compatible function tool definitions from _TOOL_SPECS."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": {
                    "type": "object",
                    "properties": spec["properties"],
                    "required": spec["required"],
                },
            },
        }
        for spec in _TOOL_SPECS
    ]


def resolve_provider(settings: Settings) -> str:
    """Resolve active LLM provider ('groq' or 'gemini') from settings."""
    pref = settings.provider.lower()
    if pref == "groq":
        if not settings.groq_api_key:
            raise ValueError("NAVIAGENT_PROVIDER=groq but GROQ_API_KEY is not set.")
        return "groq"
    if pref == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("NAVIAGENT_PROVIDER=gemini but GEMINI_API_KEY is not set.")
        return "gemini"
    if settings.groq_api_key:
        return "groq"
    if settings.gemini_api_key:
        return "gemini"
    raise ValueError("No API key set. Add GROQ_API_KEY or GEMINI_API_KEY to .env.")


class BrowserAgent:
    """Orchestrates LLM function calling (Gemini or Groq) with Playwright, SafetyGate, StepLogger, and FailureMemory."""

    def __init__(
        self,
        settings: Settings | None = None,
        safety_gate: SafetyGate | None = None,
        memory: FailureMemory | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.provider = resolve_provider(self.settings)
        self.safety_gate = safety_gate or SafetyGate(allowed_domains=self.settings.allowed_domains)
        self.memory = memory or FailureMemory(self.settings.memory_path)

        if self.provider == "gemini":
            self.client = genai.Client(api_key=self.settings.gemini_api_key)
            self.gemini_tools = [_build_gemini_tools()]
        else:
            self.client = None
            self.openai_tools = build_openai_tools()

    def _call_llm_with_retry(
        self,
        state: dict[str, Any],
        max_retries: int = 5,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Call the active LLM provider with retry/backoff, returning (text, tool_calls)."""
        delay = 2.0
        for attempt in range(max_retries):
            try:
                if self.provider == "gemini":
                    resp = self.client.models.generate_content(
                        model=self.settings.model,
                        contents=state["contents"],
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            tools=self.gemini_tools,
                            temperature=0.2,
                        ),
                    )
                    candidate = resp.candidates[0]
                    state["contents"].append(candidate.content)
                    calls = [
                        {"id": "", "name": p.function_call.name, "args": dict(p.function_call.args or {})}
                        for p in (candidate.content.parts or [])
                        if p.function_call is not None
                    ]
                    return (resp.text or "") if not calls else "", calls

                resp = httpx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.settings.groq_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.settings.groq_model,
                        "messages": state["messages"],
                        "tools": self.openai_tools,
                        "tool_choice": "auto",
                        "temperature": 0.2,
                    },
                    timeout=60.0,
                )
                if resp.status_code >= 400:
                    retry_after = resp.headers.get("retry-after")
                    extra = f" (retry in {retry_after}s)" if retry_after else ""
                    raise RuntimeError(f"Groq API {resp.status_code}{extra}: {resp.text[:400]}")
                msg = resp.json()["choices"][0]["message"]
                state["messages"].append(msg)
                raw_calls = msg.get("tool_calls") or []
                calls = [
                    {
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "args": json.loads(tc["function"].get("arguments") or "{}"),
                    }
                    for tc in raw_calls
                ]
                return (msg.get("content") or "") if not calls else "", calls
            except Exception as exc:
                msg = str(exc)
                lower = msg.lower()
                is_transient = any(
                    code in lower
                    for code in ("429", "resource_exhausted", "503", "unavailable", "timeout", "eof", "ssl", "connection")
                )
                if not is_transient or attempt == max_retries - 1:
                    raise
                if "perday" in lower or "per day" in lower:
                    raise RuntimeError(
                        f"Daily free-tier {self.provider} API quota exceeded. Switch model or API key in .env."
                    ) from exc
                match = re.search(
                    r"(?:retry|try again) in (\d+(?:\.\d+)?)s|retryDelay['\"]?:\s*['\"]?(\d+)s",
                    msg,
                    re.IGNORECASE,
                )
                if match:
                    api_wait = float(match.group(1) or match.group(2)) + 1.5
                    if api_wait > 120.0:
                        raise RuntimeError(
                            f"API requested a {api_wait/60:.0f}-minute cooldown (quota exhausted)."
                        ) from exc
                    wait_sec = min(max(delay, api_wait), 65.0)
                else:
                    wait_sec = delay
                if on_status is not None:
                    on_status(f"Rate-limited — retrying in {wait_sec:.0f}s")
                time.sleep(wait_sec)
                delay = min(delay * 2, 32.0)
        return "", []

    def _summarize_failure(self, task: str, error: str, logger: StepLogger) -> str | None:
        """Ask the active LLM for a concise root-cause lesson from the failed step trace."""
        try:
            trace = [
                {"step": s.step, "tool": s.tool, "args": s.args, "error": s.error}
                for s in logger.steps[-6:]
            ]
            prompt = (
                f"Task failed: {task}\nError: {error}\nRecent steps: {json.dumps(trace)}\n"
                "In 1-2 short sentences, state the root cause and exact fix for the next attempt."
            )
            if self.provider == "gemini":
                resp = self.client.models.generate_content(
                    model=self.settings.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                return (resp.text or "").strip() or None
            resp = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.groq_api_key}", "Content-Type": "application/json"},
                json={"model": self.settings.groq_model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
                timeout=30.0,
            )
            if resp.status_code < 400:
                return (resp.json()["choices"][0]["message"].get("content") or "").strip() or None
            return None
        except Exception:
            return None

    def run(
        self,
        task: str,
        start_url: str | None = None,
        run_id: str | None = None,
        on_screenshot: Callable[[bytes], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> RunLog:
        """Execute a plain-English web task and return the structured RunLog."""
        logger = StepLogger(logs_dir=self.settings.logs_dir, run_id=run_id)
        hints = self.memory.retrieve_hints(task)
        prompt_parts = [f"Task: {task}"]
        if start_url:
            prompt_parts.append(f"Starting URL: {start_url}")
        if hints:
            prompt_parts.append("Lessons from previous failed attempts:\n- " + "\n- ".join(hints))
        user_prompt = "\n".join(prompt_parts)

        conv_state: dict[str, Any] = (
            {"contents": [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]}
            if self.provider == "gemini"
            else {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
            }
        )

        last_tool = ""
        final_answer = ""
        success = False
        run_error: str | None = None

        with BrowserController(
            headless=self.settings.headless,
            timeout_ms=self.settings.action_timeout_ms,
            screenshots_dir=self.settings.screenshots_dir,
        ) as browser:
            for step_num in range(1, self.settings.max_steps + 1):
                if on_status is not None:
                    on_status(f"thinking (step {step_num} · {self.provider})")
                text_out, function_calls = self._call_llm_with_retry(conv_state, on_status=on_status)

                if not function_calls:
                    final_answer = text_out
                    success = True
                    break

                gemini_parts: list[types.Part] = []
                vision_parts: list[types.Part] = []
                for fc in function_calls:
                    name = fc["name"]
                    args = fc["args"]
                    last_tool = name
                    t0 = time.perf_counter()

                    element_text = ""
                    context_info: dict[str, Any] = {}
                    if name in ("click", "type_text"):
                        try:
                            context_info = browser.describe_target(
                                selector=args.get("selector", ""),
                                element_id=args.get("element_id"),
                            )
                            element_text = context_info.get("element_text", "")
                            if "selector" not in args:
                                args["selector"] = context_info.get("selector", "")
                        except Exception:
                            element_text = ""

                    decision = self.safety_gate.check(
                        name, args, element_text=element_text, context_info=context_info
                    )
                    error_msg: str | None = None

                    if decision.requires_approval and not decision.approved:
                        result: dict[str, Any] = {
                            "status": "approval_denied",
                            "reason": decision.reason,
                            "message": "Human denied this high-impact action.",
                        }
                    else:
                        try:
                            result = self._dispatch_tool(browser, name, args)
                            if name == "read_page":
                                if self.provider == "gemini" and self.settings.vision_enabled:
                                    png = browser.screenshot_bytes()
                                    vision_parts.append(types.Part.from_bytes(data=png, mime_type="image/png"))
                                    if on_screenshot is not None:
                                        on_screenshot(png)
                                elif on_screenshot is not None:
                                    on_screenshot(browser.screenshot_bytes())
                            elif on_screenshot is not None and name in (
                                "open_page", "click", "type_text", "select_option", "scroll", "go_back"
                            ):
                                on_screenshot(browser.screenshot_bytes())
                        except Exception as exc:
                            error_msg = str(exc)
                            result = {"status": "error", "error": error_msg}

                    duration_ms = (time.perf_counter() - t0) * 1000
                    logger.log_step(
                        step=step_num,
                        tool=name,
                        args=args,
                        requires_approval=decision.requires_approval,
                        approved=decision.approved,
                        result_summary=json.dumps(result),
                        duration_ms=duration_ms,
                        error=error_msg,
                    )

                    if self.provider == "gemini":
                        gemini_parts.append(types.Part.from_function_response(name=name, response=result))
                    else:
                        if name == "read_page":
                            for prev in conv_state["messages"]:
                                if prev.get("role") == "tool" and '"interactive_elements"' in prev.get("content", ""):
                                    prev["content"] = '{"status": "omitted", "note": "Superseded by newer read_page"}'
                        conv_state["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": fc["id"],
                                "content": json.dumps(result),
                            }
                        )

                if self.provider == "gemini":
                    conv_state["contents"].append(types.Content(role="user", parts=gemini_parts + vision_parts))
            else:
                run_error = f"Reached max_steps ({self.settings.max_steps}) without completing the task."
                final_answer = run_error

        if not success:
            custom_lesson = self._summarize_failure(task, run_error or "Unknown failure", logger)
            self.memory.record_failure(
                task=task,
                error=run_error or "Unknown failure",
                last_tool=last_tool,
                custom_lesson=custom_lesson,
            )

        return logger.finalize(
            task=task,
            success=success,
            answer=final_answer,
            approvals_triggered=self.safety_gate.prompts_triggered,
            approvals_approved=self.safety_gate.prompts_approved,
            approvals_denied=self.safety_gate.prompts_denied,
            error=run_error,
        )

    @staticmethod
    def _dispatch_tool(browser: BrowserController, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "open_page":
            return browser.open_page(args["url"])
        if name == "read_page":
            return browser.read_page()
        if name == "click":
            return browser.click(selector=args.get("selector", ""), element_id=args.get("element_id"))
        if name == "type_text":
            return browser.type_text(
                selector=args.get("selector", ""),
                text=args["text"],
                element_id=args.get("element_id"),
            )
        if name == "select_option":
            return browser.select_option(
                selector=args.get("selector", ""),
                value=args["value"],
                element_id=args.get("element_id"),
            )
        if name == "scroll":
            return browser.scroll(args.get("direction", "down"))
        if name == "go_back":
            return browser.go_back()
        if name == "screenshot":
            return browser.screenshot(args.get("filename", "screenshot.png"))
        return {"status": "error", "error": f"Unknown tool: {name}"}
