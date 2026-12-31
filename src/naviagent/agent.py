"""Gemini-powered Playwright browser agent loop (Multimodal + SafetyGate + FailureMemory)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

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


def _build_tool_declarations() -> types.Tool:
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="open_page",
                description="Navigate the browser to a URL.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "url": types.Schema(type=types.Type.STRING, description="Full URL to open."),
                    },
                    required=["url"],
                ),
            ),
            types.FunctionDeclaration(
                name="read_page",
                description="Read the current page's visible text, numbered interactive elements, and viewport screenshot.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={},
                ),
            ),
            types.FunctionDeclaration(
                name="click",
                description="Click an element using its numeric element_id from read_page, or a Playwright selector.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "element_id": types.Schema(type=types.Type.INTEGER, description="Numeric element id from read_page."),
                        "selector": types.Schema(type=types.Type.STRING, description="Fallback Playwright selector."),
                    },
                ),
            ),
            types.FunctionDeclaration(
                name="type_text",
                description="Type text into an input or textarea element using element_id or selector.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "element_id": types.Schema(type=types.Type.INTEGER, description="Numeric element id from read_page."),
                        "selector": types.Schema(type=types.Type.STRING, description="Fallback input selector."),
                        "text": types.Schema(type=types.Type.STRING, description="Text to enter."),
                    },
                    required=["text"],
                ),
            ),
            types.FunctionDeclaration(
                name="select_option",
                description="Select an option in a <select> dropdown by value or visible label.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "element_id": types.Schema(type=types.Type.INTEGER, description="Numeric element id from read_page."),
                        "selector": types.Schema(type=types.Type.STRING, description="Fallback select selector."),
                        "value": types.Schema(type=types.Type.STRING, description="Option value or label."),
                    },
                    required=["value"],
                ),
            ),
            types.FunctionDeclaration(
                name="scroll",
                description="Scroll the page up or down.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "direction": types.Schema(type=types.Type.STRING, description="'down' or 'up'."),
                    },
                    required=["direction"],
                ),
            ),
            types.FunctionDeclaration(
                name="go_back",
                description="Navigate back to the previous page.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={},
                ),
            ),
            types.FunctionDeclaration(
                name="screenshot",
                description="Save a screenshot of the current page to disk.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "filename": types.Schema(type=types.Type.STRING, description="Output filename."),
                    },
                ),
            ),
        ]
    )


class BrowserAgent:
    """Orchestrates Gemini function calling with Playwright, SafetyGate, StepLogger, and FailureMemory."""

    def __init__(
        self,
        settings: Settings | None = None,
        safety_gate: SafetyGate | None = None,
        memory: FailureMemory | None = None,
    ) -> None:
        self.settings = settings or Settings()
        if not self.settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set. Add it to .env or your environment.")
        self.client = genai.Client(api_key=self.settings.gemini_api_key)
        self.safety_gate = safety_gate or SafetyGate(allowed_domains=self.settings.allowed_domains)
        self.memory = memory or FailureMemory(self.settings.memory_path)
        self.tools = [_build_tool_declarations()]

    def _generate_with_retry(self, contents: list[types.Content], max_retries: int = 5):
        """Call Gemini generate_content with backoff, honoring API retryDelay on 429/503 errors."""
        delay = 2.0
        for attempt in range(max_retries):
            try:
                return self.client.models.generate_content(
                    model=self.settings.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        tools=self.tools,
                        temperature=0.2,
                    ),
                )
            except Exception as exc:
                msg = str(exc)
                lower = msg.lower()
                is_transient = any(
                    code in lower
                    for code in ("429", "resource_exhausted", "503", "unavailable", "timeout", "eof", "ssl", "connection")
                )
                if not is_transient or attempt == max_retries - 1:
                    raise
                match = re.search(r"retry in (\d+(?:\.\d+)?)s|retryDelay['\"]?:\s*['\"]?(\d+)s", msg, re.IGNORECASE)
                if match:
                    api_wait = float(match.group(1) or match.group(2)) + 1.5
                    wait_sec = min(max(delay, api_wait), 65.0)
                else:
                    wait_sec = delay
                time.sleep(wait_sec)
                delay = min(delay * 2, 32.0)

    def _summarize_failure(self, task: str, error: str, logger: StepLogger) -> str | None:
        """Ask Gemini for a concise root-cause lesson from the failed step trace."""
        try:
            trace = [
                {"step": s.step, "tool": s.tool, "args": s.args, "error": s.error}
                for s in logger.steps[-6:]
            ]
            prompt = (
                f"Task failed: {task}\nError: {error}\nRecent steps: {json.dumps(trace)}\n"
                "In 1-2 short sentences, state the root cause and exact fix for the next attempt."
            )
            resp = self.client.models.generate_content(
                model=self.settings.model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1),
            )
            return (resp.text or "").strip() or None
        except Exception:
            return None

    def run(self, task: str, start_url: str | None = None, run_id: str | None = None) -> RunLog:
        """Execute a plain-English web task and return the structured RunLog."""
        logger = StepLogger(logs_dir=self.settings.logs_dir, run_id=run_id)
        hints = self.memory.retrieve_hints(task)
        prompt_parts = [f"Task: {task}"]
        if start_url:
            prompt_parts.append(f"Starting URL: {start_url}")
        if hints:
            prompt_parts.append("Lessons from previous failed attempts:\n- " + "\n- ".join(hints))

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text="\n".join(prompt_parts))])
        ]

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
                response = self._generate_with_retry(contents)

                candidate = response.candidates[0]
                contents.append(candidate.content)

                function_calls = [
                    part.function_call
                    for part in (candidate.content.parts or [])
                    if part.function_call is not None
                ]

                if not function_calls:
                    final_answer = response.text or ""
                    success = True
                    break

                tool_response_parts: list[types.Part] = []
                vision_parts: list[types.Part] = []
                for fc in function_calls:
                    name = fc.name
                    args = dict(fc.args or {})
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
                            if name == "read_page" and self.settings.vision_enabled:
                                png = browser.screenshot_bytes()
                                vision_parts.append(types.Part.from_bytes(data=png, mime_type="image/png"))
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

                    tool_response_parts.append(
                        types.Part.from_function_response(
                            name=name,
                            response=result,
                        )
                    )

                contents.append(types.Content(role="user", parts=tool_response_parts + vision_parts))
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
