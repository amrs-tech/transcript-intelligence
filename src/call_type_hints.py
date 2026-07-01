from __future__ import annotations

import re


def strong_call_type_hint(meeting_title: str) -> tuple[str | None, str]:
    """High-precision metadata hint from title conventions.

    These are not broad keyword rules. They capture explicit meeting naming
    patterns in the dataset and are used as guardrails for LLM call-type output.
    """
    title = str(meeting_title or "")
    normalized = title.lower()

    if re.search(r"\bsupport case\s*#", normalized):
        return "support", "Title contains explicit Support Case number."

    if normalized.startswith("aegis /"):
        return "external_account", "Title follows Aegis / customer account-facing naming pattern."

    internal_patterns = [
        "standup",
        "sprint",
        "retro",
        "all hands",
        "team -",
        "launch readiness",
        "launch day checklist",
        "ga deployment",
        "roadmap",
        "root cause analysis",
        "remediation plan",
        "war room",
        "post-incident review",
        "competitive response strategy",
        "competitive threat assessment",
        "competitive landscape review",
        "win/loss analysis",
        "adoption metrics review",
        "final review",
        "scalability concerns",
        "customer impact assessment",
    ]
    if any(pattern in normalized for pattern in internal_patterns):
        return "internal", "Title matches internal operating, incident, roadmap, or planning pattern."

    urgent_customer_issue = re.search(r"^urgent:\s+.+\s+-\s+.+(down|issue|failure|error|not working)", normalized)
    if urgent_customer_issue:
        return "support", "Title is an urgent named-customer issue without account-review framing."

    return None, ""
