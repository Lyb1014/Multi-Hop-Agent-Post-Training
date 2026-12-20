"""Deterministic evaluation helpers. No reference answers are used by the actor."""

import json, re, string, unicodedata, collections, math
from tools import validate_arguments


def parse_action(text):
    text = text.strip()
    # qwen3_nothink may emit the empty thought marker, but no hidden thoughts are required.
    text = re.sub(r"^<think>\s*</think>\s*", "", text)
    if "<tool_call>" in text or "</tool_call>" in text:
        m = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
        if not m:
            raise ValueError("malformed_or_multiple_tool_calls")
        fn = json.loads(m.group(1))
        if (
            not isinstance(fn, dict)
            or set(fn) != {"name", "arguments"}
            or fn["name"] != "search"
        ):
            raise ValueError("invalid_function")
        validate_arguments(fn["arguments"])
        return "tool", fn
    if not text or "<tool_" in text or "<think>" in text:
        raise ValueError("empty_or_unclosed_output")
    # Bare action JSON is a protocol failure, not a final answer.
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and ("arguments" in obj or "name" in obj):
                raise ValueError("tool_missing_delimiters")
        except json.JSONDecodeError:
            pass
    return "answer", text


def extract_answer(text):
    text = text.strip()
    m = re.fullmatch(r"<answer>\s*(.*?)\s*</answer>", text, re.S)
    if m:
        text = m.group(1)
    text = re.sub(r"^(?:final answer|answer)\s*:\s*", "", text, flags=re.I)
    return text.strip()


def normalize(text):
    text = unicodedata.normalize("NFKC", extract_answer(text)).lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_scores(pred, gold):
    a, b = normalize(pred), normalize(gold)
    at = a.split()
    bt = b.split()
    common = sum((collections.Counter(at) & collections.Counter(bt)).values())
    f1 = 2 * common / (len(at) + len(bt)) if at and bt else float(at == bt)
    return {"exact_match": int(a == b and bool(b)), "token_f1": f1}
