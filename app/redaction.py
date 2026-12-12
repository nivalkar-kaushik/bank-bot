"""Masks personal identifiers in text before it is written to a log.

The rules match identifiers with a fixed shape: email addresses, PAN, Aadhaar
numbers, Indian phone numbers and account numbers. Names, free-text addresses and
anything else without a fixed shape pass through unchanged; catching those needs a
named-entity model (for example Microsoft Presidio), or keeping the text out of logs.

Masking more than needed is the safe failure: a 12-digit transaction reference
that looks like an Aadhaar number is masked too.
"""

import logging
import re

_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
    # Before the phone rule, so 12 digits are not read as a 10-digit phone number plus 2.
    (re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"), "[AADHAAR]"),
    (re.compile(r"(?:\+91[ -]?)?\b[6-9]\d{4}[ -]?\d{5}\b"), "[PHONE]"),
    # Keeps the last two digits, like a card number's last four, so log lines about
    # different accounts can still be told apart.
    (re.compile(r"\bACC\d{2}(\d{2})\b"), r"ACC**\1"),
]


def redact(text: str) -> str:
    """text with every identifier the rules recognise replaced by a mask."""
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text


class RedactingFilter(logging.Filter):
    """Logging filter that redacts a record's message and string arguments.

    Uvicorn's access log writes each request path, and paths such as
    /accounts/ACC1011/balance carry account numbers.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        return True  # keep the record, now redacted
