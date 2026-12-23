"""Optional Groq chat helper; callers provide a deterministic fallback."""

from config import GROQ_API_KEY, GROQ_MODEL


def policy_check(category: str) -> str:
    """Return fixed, local guidance for a supported ticket category."""
    guidance = {
        "billing": "Do not guarantee refunds. Billing can investigate charges using the charge date and last four payment digits.",
        "bug": "Do not promise a fix or timeline. Collect the error, affected feature, start time, and app or browser version.",
        "access": "Never request a password or verification code. Account recovery requires ownership verification.",
        "other": "Use only confirmed help information and route requests needing a policy decision to a support specialist.",
    }
    return guidance.get(category, guidance["other"])


def groq_chat(system_prompt: str, user_prompt: str) -> str | None:
    if not GROQ_API_KEY:
        return None
    try:
        from groq import Groq

        client = Groq(api_key=GROQ_API_KEY)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        # A provider/network issue should not prevent the no-key workflow from working.
        return None
