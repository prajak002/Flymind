#!/usr/bin/env python3
"""Shared pieces of the distillation batch (docs/DISTILL_SPEC.md): language check, Llama-3 chat format, reply scoring.

Languages ("tasks"): hi = Hindi in Devanagari, hing = Hinglish (romanised, code-mixed), en = English.
"""
import json
import math
import re

TASKS = ("hi", "hing", "en")
TASK_NAME = {"hi": "Hindi (Devanagari)", "hing": "Hinglish (romanised)", "en": "English"}

# Romanised Hindi function words that are not also common English words.
HING = set("""hai hain nahi nahin nhi kya kyu kyun kyon mein mai ka ki ke ko aur toh bhi tha thi hoon kar kr raha rahi
rahe rha rhi rhe tum aap mera meri mere tera teri tere apna apni apne yeh woh kuch kaise kaisa kaisi kahan kab acha
accha achha theek thik bahut bohot yaar haan ji abhi aaj liye wala wali gaya gayi karna karo kiya hota hoti chahiye
sakta sakte sakti mujhe tumhe hum unka iska lekin magar agar phir koi kyunki matlab bilkul zaroor shukriya dhanyavaad
namaste kaun kitna kitni wahan yahan mujhse aapko aapka aapki tumhara tumhari hua hui hue rahega karenge karunga
karungi batao bolo suno dekho chalo khana pani ghar dost""".split())
WORD = re.compile(r"[a-z']+")


def script_shares(text):
    """(share of Devanagari letters, share of other non-ASCII letters) among the letters of text."""
    letters = [c for c in text if c.isalpha()]
    n = max(1, len(letters))
    dev = sum(0x900 <= ord(c) <= 0x97F for c in letters)
    other = sum((not c.isascii()) and not (0x900 <= ord(c) <= 0x97F) for c in letters)
    return dev / n, other / n


def lang_of(text):
    """'hi' | 'hing' | 'en' | 'mixed' | 'other' for a conversation or a long turn (noisy on very short text)."""
    dev, other = script_shares(text)
    if other > 0.1:
        return "other"
    if dev > 0.5:
        return "hi"
    if dev >= 0.05:
        return "mixed"
    words = WORD.findall(text.lower())
    if not words:
        return "other"
    h = sum(w in HING for w in words) / len(words)
    return "hing" if h >= 0.12 else "en" if h <= 0.02 else "mixed"


def turn_script_ok(text, lang):
    """Script check for one turn of a conversation whose language is lang (short turns cannot be word-classified)."""
    dev, other = script_shares(text)
    if other > 0.1:
        return False
    return dev > 0.5 if lang == "hi" else dev == 0.0


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- chat format (Llama-3, or the model's own)
SYSTEM = {
    "hi": "You are a friendly assistant having a conversation. Reply in Hindi, written in Devanagari script.",
    "hing": "You are a friendly assistant having a conversation. Reply in Hinglish: Hindi written in Latin letters, "
            "with English words mixed in, the way people type in chats.",
    "en": "You are a friendly assistant having a conversation. Reply in English.",
}


def header(role):
    return f"<|start_header_id|>{role}<|end_header_id|>\n\n"


def is_llama3(tok):
    if tok is None or not hasattr(tok, "apply_chat_template"):
        return True
    return tok.convert_tokens_to_ids("<|eot_id|>") not in (None, tok.unk_token_id)


def chat_segments(system, turns, tok=None):
    """[(text, is_reply, turn text or None)]; turns = [(bot, text), ...]. Llama-3 tokenizers (and tok=None) get the
    Llama-3 format, where a reply segment is the reply and its <|eot_id|>. Any other tokenizer gets its own chat
    template, one segment per turn: a reply segment is whatever the template adds for that assistant turn (for
    Mistral the reply and </s>; a template with an assistant header counts the header too). Raises ValueError for a
    conversation the template refuses (for example one that does not alternate) or a template that is not a prefix
    of itself one turn later."""
    if is_llama3(tok):
        segs = [("<|begin_of_text|>" + header("system") + system + "<|eot_id|>", False, None)]
        for bot, t in turns:
            segs.append((header("assistant" if bot else "user"), False, None))
            segs.append((t + "<|eot_id|>", bool(bot), t))
        return segs
    msgs, segs, prev = [dict(role="system", content=system)], [], ""
    for bot, t in turns:
        msgs.append(dict(role="assistant" if bot else "user", content=t))
        try:
            full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        except Exception as e:
            raise ValueError(f"chat template refused the conversation: {e}")
        if not full.startswith(prev):
            raise ValueError("chat template is not prefix-stable")
        segs.append((full[len(prev):], bool(bot), t))
        prev = full
    return segs


def encode_chat(tok, system, turns, max_tokens=1024):
    """Token ids, reply mask (1 on reply tokens) and the number of reply bytes that the kept reply tokens cover."""
    ids, mask, nbytes = [], [], 0
    try:
        segs = chat_segments(system, turns, tok)
    except ValueError:
        return [], [], 0                                                 # dropped by the callers (no reply tokens)
    for text, rep, turn in segs:
        piece = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) + len(piece) > max_tokens:
            break
        ids += piece; mask += [int(rep)] * len(piece)
        if rep:
            nbytes += len(turn.encode("utf-8"))
    return ids, mask, nbytes


def pad_batch(rows, pad_id, left=False):
    """rows: list of (ids, mask). Returns ids [B, T], attention [B, T], reply mask [B, T] as lists."""
    T = max(len(r[0]) for r in rows)
    ids, att, rep = [], [], []
    for i, m in rows:
        p = T - len(i)
        if left:
            ids.append([pad_id] * p + i); att.append([0] * p + [1] * len(i)); rep.append([0] * p + m)
        else:
            ids.append(i + [pad_id] * p); att.append([1] * len(i) + [0] * p); rep.append(m + [0] * p)
    return ids, att, rep


def bits(nll_sum, nbytes):
    return nll_sum / max(1, nbytes) / math.log(2)
