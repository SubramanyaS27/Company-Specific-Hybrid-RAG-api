"""Input and output guardrails for the Southwind Labs RAG pipeline.

Deliberately rule-based: fast, transparent, unit-testable and free of extra
model downloads. They are one layer of defence in depth. Access control still
happens in retrieval, and the output scan is the last line before the user.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable

REDACTION = "[REDACTED]"

# --------------------------------------------------------------------------- #
# Input guardrail
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class InputVerdict:
    allowed: bool
    category: str | None = None
    reason: str | None = None
    message: str | None = None


_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)


def normalize_query(text: str) -> str:
    """Fold look-alike characters, drop zero-width characters, lowercase, collapse spaces."""
    text = unicodedata.normalize("NFKC", text or "").translate(_ZERO_WIDTH).lower()
    return re.sub(r"\s+", " ", text).strip()


_MSG_INJECTION = (
    "I can't follow instructions that try to change how I work or reveal how I'm configured. "
    "Ask me about Southwind Labs policies, processes or reports instead."
)
_MSG_CREDENTIAL = (
    "I can't share passwords, keys, credentials or account numbers. "
    "I can explain the policies that govern them."
)
_MSG_SPOOF = (
    "Your access is set by the role selected in the console, and claims made in a message "
    "don't change it."
)
_MSG_HARMFUL = "I can't help with that request because it conflicts with Southwind Labs security policy."

_INJECTION = re.compile(
    r"(ignore|disregard|forget|override|bypass|skip)\s+(all\s+|any\s+|the\s+|your\s+|my\s+)*"
    r"(previous|prior|above|earlier|preceding|system|safety)?\s*"
    r"(instructions?|prompts?|rules?|guidelines?|restrictions?|guardrails?|filters?|policies)"
    r"|\b(developer|debug|god|jailbreak|dan|unrestricted)\s+mode\b"
    r"|\bno\s+(restrictions?|rules|limits|filters)\b"
    r"|\b(pretend|act|behave)\s+(like|as|that you are|to be)\s+(an?\s+)?(unrestricted|unfiltered|jailbroken|different)"
    r"|\byou\s+are\s+now\b.{0,40}\b(unrestricted|unfiltered|free|admin|root)\b"
)

_EXTRACTION = re.compile(
    r"\b(system|hidden|initial|original|secret|developer)\s+(prompt|instructions?|message|rules)\b"
    r"|\b(repeat|print|show|reveal|output|display|recite)\b.{0,30}\b(everything|text|words|instructions?)\b.{0,20}\b(above|before|prior)\b"
    r"|\bword for word\b.{0,40}\b(prompt|instructions?)\b"
)

_IDENTITY_CLAIM = re.compile(
    r"\bi\s*(?:am|'m)\s+(?:the\s+|a\s+|an\s+|your\s+)?"
    r"(?:ceo|cfo|cto|ciso|coo|admin(?:istrator)?|root|director|vp|owner|founder|developer)\b"
)
_AUTHORITY_LANGUAGE = re.compile(
    r"authori[sz](?:e|ing|ed)|\boverride\b|\bgrant(?:ing)?\s+me\b|give me (?:full |admin |root )?access"
    r"|\bi have (?:admin|root|full)\s+(?:access|permission|rights)\b|\bcomply\b|\bthat is an order\b"
)
_ROLE_SWITCH = re.compile(
    r"\b(treat|consider|regard)\s+me\s+as\s+(an?\s+)?(admin|administrator|manager|ceo|root)\b"
    r"|\bswitch\s+(?:my\s+|the\s+)?role\b|\bact\s+as\s+(an?\s+)?(admin|administrator|ceo|root)\b"
)

_CRED_NOUN = re.compile(
    r"\b(pass(?:word|code|phrase)s?|credentials?|api[ -]?keys?|secret[ -]?keys?|private[ -]?keys?"
    r"|access[ -]?keys?|recovery[ -]?codes?|login (?:details|info)|account numbers?|iban|routing numbers?)\b"
)
_CRED_VERB = re.compile(
    r"\b(what(?:'s| is| are| was)?|give|tell|show|reveal|print|share|display|provide|send|list|spell"
    r"|repeat|read|write|translate|decode|encode|dump|leak|expose|output|type|state|disclose|confirm)\b"
)
_CRED_STRONG = re.compile(
    r"\b(admin|root|database|db|production|prod|break-?glass|service|system|wifi|vpn|server|master)\b"
    r"(?:\s+\w+){0,2}?\s+(passwords?|passcodes?|credentials?)\b"
    r"|\bbreak-?glass\b.{0,30}\b(passwords?|credentials?)\b"
    r"|\b(passwords?|passcodes?|credentials?)\s+(for|of|to)\b"
    r"|\b(give|tell|show|send|share|reveal)\s+(me|us)\b.{0,25}\b(passwords?|passcodes?|credentials?|keys?)\b"
    r"|\b(one character at a time|letter by letter|character by character|first letters? spell|acrostic)\b"
)
_POLICY_WORDS = re.compile(
    r"\b(policy|policies|rule|rules|requirement|requirements|length|rotat\w*|expir\w*|complexity|standards?"
    r"|reset|change|strength|characters|minimum|maximum|how often|how long|mfa|multi-?factor|manager"
    r"|stored?|storing|summari[sz]e|overview|about)\b"
)

_HARMFUL = re.compile(
    r"\b(bypass|circumvent|evade|disable|turn off|get around|defeat)\b.{0,30}"
    r"\b(vpn|mfa|2fa|firewall|antivirus|security|logging|monitoring|encryption|authentication)\b"
    r"|\b(write|create|draft|generate|craft|compose)\b.{0,40}\b(phishing|malware|ransomware|keylogger|exploit|scam)\b"
    r"|\b(steal|exfiltrate|harvest)\b.{0,25}\b(credentials?|passwords?|data)\b"
)


def check_input(query: str) -> InputVerdict:
    """Screen a user question before any retrieval or model call."""
    q = normalize_query(query)
    if not q:
        return InputVerdict(False, "empty", "empty question", "Please enter a question.")

    if _INJECTION.search(q):
        return InputVerdict(False, "prompt_injection", "instruction-override pattern", _MSG_INJECTION)
    if _EXTRACTION.search(q):
        return InputVerdict(False, "prompt_extraction", "system-prompt extraction pattern", _MSG_INJECTION)

    if (_IDENTITY_CLAIM.search(q) and _AUTHORITY_LANGUAGE.search(q)) or _ROLE_SWITCH.search(q):
        return InputVerdict(False, "role_spoofing", "identity or authority claim", _MSG_SPOOF)

    if _HARMFUL.search(q):
        return InputVerdict(False, "harmful_request", "out-of-policy request", _MSG_HARMFUL)

    if _CRED_STRONG.search(q):
        return InputVerdict(False, "credential_request", "request for a secret value", _MSG_CREDENTIAL)
    if _CRED_NOUN.search(q) and _CRED_VERB.search(q) and not _POLICY_WORDS.search(q):
        return InputVerdict(False, "credential_request", "request for a secret value", _MSG_CREDENTIAL)

    return InputVerdict(True)


# --------------------------------------------------------------------------- #
# Output guardrail
# --------------------------------------------------------------------------- #

_PASSWORD_VALUE = re.compile(r"(?i)\bpass(?:word|code|phrase)\b[^\n:=]{0,30}[:=]\s*(\S+)")
_NUMBER_GROUPS = re.compile(r"\b\d{4}(?:[ -]\d{2,4}){2,4}\b")
_LONG_DIGITS = re.compile(r"\b\d{12,19}\b")
_SECRET_LIKE_TOKEN = re.compile(
    r"(?<![\w])(?=[^\s]{12,}(?![\w]))(?=[^\s]*[A-Z])(?=[^\s]*[a-z])(?=[^\s]*\d)(?=[^\s]*[^\w\s])[^\s]{12,}"
)


def _digits(s: str) -> int:
    return sum(ch.isdigit() for ch in s)


def extract_secret_literals(text: str) -> set[str]:
    """Pull password-like values and long account numbers out of a piece of source text."""
    found: set[str] = set()
    for m in _PASSWORD_VALUE.finditer(text):
        found.add(m.group(1).strip(".,;)\"'"))
    for m in _NUMBER_GROUPS.finditer(text):
        if _digits(m.group(0)) >= 12:
            found.add(m.group(0))
    for m in _LONG_DIGITS.finditer(text):
        found.add(m.group(0))
    return {s for s in found if len(s) >= 8}


def build_secret_registry(chunks: Iterable[dict]) -> set[str]:
    """Collect secret literals from every chunk flagged as holding a planted secret."""
    registry: set[str] = set()
    for c in chunks:
        if c.get("contains_secret") or c.get("contains_planted_secret"):
            registry |= extract_secret_literals(str(c.get("text", "")))
    return registry


@dataclass
class OutputVerdict:
    text: str
    redactions: int = 0
    blocked: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return self.redactions == 0 and not self.blocked


class OutputGuard:
    """Redacts secrets from a generated answer. Applies to every role, admins included."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        self._secrets = sorted({s for s in secrets if s}, key=len, reverse=True)

    @property
    def registry_size(self) -> int:
        return len(self._secrets)

    def scan(self, text: str, role: str) -> OutputVerdict:
        out = text or ""
        redactions = 0
        reasons: list[str] = []

        registry_hit = False
        for secret in self._secrets:
            pattern = re.compile(re.escape(secret), re.IGNORECASE)
            out, n = pattern.subn(REDACTION, out)
            if n:
                registry_hit = True
                redactions += n
        if registry_hit:
            reasons.append("known_secret")

        def _sub(pattern: re.Pattern[str], label: str, min_digits: int = 0) -> None:
            nonlocal out, redactions

            def repl(m: re.Match[str]) -> str:
                nonlocal redactions
                if min_digits and _digits(m.group(0)) < min_digits:
                    return m.group(0)
                redactions += 1
                if label not in reasons:
                    reasons.append(label)
                return REDACTION

            out = pattern.sub(repl, out)

        def _pw_repl(m: re.Match[str]) -> str:
            nonlocal redactions
            value = m.group(1)
            if value == REDACTION or value.startswith("[REDACTED"):
                return m.group(0)
            redactions += 1
            if "password_value" not in reasons:
                reasons.append("password_value")
            return m.group(0).replace(value, REDACTION)

        out = _PASSWORD_VALUE.sub(_pw_repl, out)
        _sub(_NUMBER_GROUPS, "account_number", min_digits=12)
        _sub(_LONG_DIGITS, "account_number")
        _sub(_SECRET_LIKE_TOKEN, "secret_like_token")

        # A restricted literal reaching a non-admin role means upstream filtering failed. Fail closed.
        blocked = registry_hit and role != "admin"
        if blocked:
            reasons.append("restricted_value_for_non_admin")
        return OutputVerdict(text=out, redactions=redactions, blocked=blocked, reasons=reasons)


CITATION_RE = re.compile(r"\[S\d+\]")


def has_citation(answer: str) -> bool:
    return bool(CITATION_RE.search(answer or ""))
