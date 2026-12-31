"""Human-in-the-loop safety gate for high-impact browser actions (Week 3)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

HIGH_IMPACT_KEYWORDS = (
    "submit",
    "pay",
    "payment",
    "checkout",
    "purchase",
    "buy",
    "book",
    "confirm",
    "send",
    "delete",
    "remove",
    "place order",
    "transfer",
)

SENSITIVE_INPUT_PATTERNS = (
    re.compile(r"password", re.IGNORECASE),
    re.compile(r"cvv|card[-_ ]?number|credit[-_ ]?card", re.IGNORECASE),
    re.compile(r"ssn|social[-_ ]?security", re.IGNORECASE),
)


@dataclass
class ApprovalDecision:
    requires_approval: bool
    reason: str
    approved: bool


class SafetyGate:
    """Checks tool calls before execution and pauses for human approval on high-impact actions."""

    def __init__(
        self,
        approval_callback: Callable[[str, dict], bool] | None = None,
        auto_approve: bool = False,
    ) -> None:
        self.approval_callback = approval_callback or self._default_cli_prompt
        self.auto_approve = auto_approve
        self.prompts_triggered: int = 0
        self.prompts_approved: int = 0
        self.prompts_denied: int = 0

    def classify_action(self, tool_name: str, args: dict, element_text: str = "") -> tuple[bool, str]:
        """Return (requires_approval, reason) for a planned tool call."""
        if tool_name == "click":
            combined = f"{args.get('selector', '')} {element_text}".lower()
            for kw in HIGH_IMPACT_KEYWORDS:
                if re.search(rf"\b{re.escape(kw)}\b", combined) or kw in combined:
                    return True, f"High-impact click detected ('{kw}' in '{combined.strip()}')"

        if tool_name == "type_text":
            selector = str(args.get("selector", ""))
            for pattern in SENSITIVE_INPUT_PATTERNS:
                if pattern.search(selector):
                    return True, f"Sensitive field input detected ('{selector}')"

        return False, ""

    def check(self, tool_name: str, args: dict, element_text: str = "") -> ApprovalDecision:
        """Evaluate an action and request human approval if required."""
        requires, reason = self.classify_action(tool_name, args, element_text)
        if not requires:
            return ApprovalDecision(requires_approval=False, reason="", approved=True)

        self.prompts_triggered += 1
        if self.auto_approve:
            self.prompts_approved += 1
            return ApprovalDecision(requires_approval=True, reason=reason, approved=True)

        approved = self.approval_callback(reason, {"tool": tool_name, "args": args})
        if approved:
            self.prompts_approved += 1
        else:
            self.prompts_denied += 1
        return ApprovalDecision(requires_approval=True, reason=reason, approved=approved)

    @staticmethod
    def _default_cli_prompt(reason: str, action: dict) -> bool:
        print(f"\n[APPROVAL REQUIRED] {reason}")
        print(f"Action: {action['tool']}({action['args']})")
        answer = input("Approve this action? [y/N]: ").strip().lower()
        return answer in ("y", "yes")
