"""Gemini-powered Playwright browser agent loop (Week 2 + Week 3 + Memory)."""

from __future__ import annotations

import json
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
2. Use the exact CSS / testid / text selectors returned by `read_page` (`interactive_elements`).
3. After typing into search/filter fields, remember to click the Search or Filter button if the page has one, then call `read_page` to verify results.
4. Never invent prices, names, or statuses—only report values you directly observed from `read_page`.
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
                description="Read the current page's visible text and interactive elements with selectors.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={},
                ),
            ),
            types.FunctionDeclaration(
                name="click",
                description="Click an element using a selector from read_page (e.g. '#search-btn', 'text=Flights').",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "selector": types.Schema(type=types.Type.STRING, description="Playwright selector."),
                    },
                    required=["selector"],
                ),
            ),
            types.FunctionDeclaration(
                name="type_text",
                description="Type text into an input or textarea element.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "selector": types.Schema(type=types.Type.STRING, description="Input selector."),
                        "text": types.Schema(type=types.Type.STRING, description="Text to enter."),
                    },
                    required=["selector", "text"],
                ),
            ),
            types.FunctionDeclaration(
                name="select_option",
                description="Select an option in a <select> dropdown by value or visible label.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "selector": types.Schema(type=types.Type.STRING, description="Select element selector."),
                        "value": types.Schema(type=types.Type.STRING, description="Option value or label."),
                    },
                    required=["selector", "value"],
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
                description="Take a screenshot of the current page.",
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
        self.safety_gate = safety_gate or SafetyGate()
        self.memory = memory or FailureMemory(self.settings.memory_path)
        self.tools = [_build_tool_declarations()]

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
                response = self.client.models.generate_content(
                    model=self.settings.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        tools=self.tools,
                        temperature=0.2,
                    ),
                )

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
                for fc in function_calls:
                    name = fc.name
                    args = dict(fc.args or {})
                    last_tool = name
                    t0 = time.perf_counter()

                    element_text = ""
                    if name == "click" and "selector" in args:
                        try:
                            element_text = browser._safe_inner_text(
                                browser._resolve_locator(args["selector"])
                            )
                        except Exception:
                            element_text = ""

                    decision = self.safety_gate.check(name, args, element_text=element_text)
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

                contents.append(types.Content(role="user", parts=tool_response_parts))
            else:
                run_error = f"Reached max_steps ({self.settings.max_steps}) without completing the task."
                final_answer = run_error

        if not success:
            self.memory.record_failure(task=task, error=run_error or "Unknown failure", last_tool=last_tool)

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
            return browser.click(args["selector"])
        if name == "type_text":
            return browser.type_text(args["selector"], args["text"])
        if name == "select_option":
            return browser.select_option(args["selector"], args["value"])
        if name == "scroll":
            return browser.scroll(args.get("direction", "down"))
        if name == "go_back":
            return browser.go_back()
        if name == "screenshot":
            return browser.screenshot(args.get("filename", "screenshot.png"))
        return {"status": "error", "error": f"Unknown tool: {name}"}
