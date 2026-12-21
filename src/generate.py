"""Answer generation: prompt building and LLM clients.

Two back-ends with the same interface `generate(system, user) -> str`:

* GroqClient    - hosted model through Groq's OpenAI-compatible API (live apps).
* LocalHFClient - Qwen3 run with Hugging Face Transformers in 4-bit on a Colab
                  GPU (the evaluation runs reported in the report).
"""
from __future__ import annotations

import os
import re
import time

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
NOT_FOUND = "NOT_FOUND"


def strip_thinking(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def format_context(chunks: list[dict], label_fn) -> str:
    """chunks: list of dicts with at least 'chunk_text'. label_fn(chunk) -> citation label."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] ({label_fn(c)})\n{c['chunk_text']}")
    return "\n\n".join(parts)


def build_rag_prompt(question: str, context: str, domain_rules: str = "") -> tuple[str, str]:
    system = (
        "You answer questions using ONLY the numbered context passages provided. "
        "Rules:\n"
        "1. Use only facts stated in the passages. Do not add outside knowledge.\n"
        "2. After each sentence, cite the passage numbers it comes from, like [1] or [2][3].\n"
        f"3. If the passages do not contain the answer, reply exactly: {NOT_FOUND}\n"
        "4. Be concise: at most 6 sentences, in plain language.\n"
        + (domain_rules.strip() + "\n" if domain_rules else "")
    )
    user = f"Context passages:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    return system, user


def build_closed_book_prompt(question: str) -> tuple[str, str]:
    """Baseline: the same model answering without any retrieved context."""
    system = "Answer the question concisely in at most 6 sentences, in plain language."
    return system, f"Question: {question}\n\nAnswer:"


class GroqClient:
    """Groq's OpenAI-compatible chat API. Needs GROQ_API_KEY.

    The model id comes from GROQ_MODEL, else the first entry of FALLBACKS that
    works. Groq retires models often: check https://console.groq.com/docs/models
    """
    FALLBACKS = ["qwen/qwen3.8-27b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"]

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = 30):
        from openai import OpenAI
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        self.client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=timeout)
        preferred = model or os.environ.get("GROQ_MODEL")
        self.models = ([preferred] if preferred else []) + [m for m in self.FALLBACKS if m != preferred]
        self.model = self.models[0]

    def generate(self, system: str, user: str, max_tokens: int = 400, temperature: float = 0.1) -> str:
        last_err = None
        for model in [self.model] + [m for m in self.models if m != self.model]:
            try:
                resp = self.client.chat.completions.create(
                    model=model, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                self.model = model
                return strip_thinking(resp.choices[0].message.content)
            except Exception as e:  # model retired, rate limit, network ...
                last_err = e
                if "rate" in str(e).lower() or "429" in str(e):
                    time.sleep(5)
        raise RuntimeError(f"LLM request failed: {last_err}")


class LocalHFClient:
    """Qwen3 in 4-bit with Transformers + bitsandbytes (Colab GPU)."""

    def __init__(self, model_name: str = "Qwen/Qwen3-8B", load_in_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_quant_type="nf4") if load_in_4bit else None
        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto",
                                                          quantization_config=quant,
                                                          torch_dtype=torch.float16)

    def generate(self, system: str, user: str, max_tokens: int = 400, temperature: float = 0.1) -> str:
        import torch
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)  # Qwen3 non-thinking mode
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-5), top_p=0.9)
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return strip_thinking(text)


def is_not_found(answer: str) -> bool:
    return NOT_FOUND in (answer or "")


_REFERS = re.compile(r"\b(it|its|that|this|these|those|they|them|their|he|she|one|ones|above|previous|"
                     r"more|again|same|also|example|examples|simpler|simply|elaborate|explain)\b", re.I)


def needs_context(question: str) -> bool:
    """A follow-up such as 'explain that more simply' or 'why?' needs the earlier turns."""
    return bool(_REFERS.search(question)) or len(question.split()) <= 3


def condense_question(llm, history: list[dict], question: str, turns: int = 2) -> str:
    """Rewrite a follow-up into a standalone question using the last few turns of the chat,
    so the retriever searches for the right topic. Returns the question unchanged on failure."""
    if llm is None or not history or not needs_context(question):
        return question
    convo = "\n".join(f"Student: {t['q']}\nAssistant: {(t.get('a') or '')[:600]}" for t in history[-turns:])
    system = ("Rewrite the student's last message as one standalone question that can be understood "
              "without the conversation. Keep the student's meaning and wording; only replace references "
              "such as 'it' or 'that' with what they refer to. If the message is already standalone, "
              "return it unchanged. Output only the question.")
    try:
        out = llm.generate(system, f"{convo}\n\nStudent's last message: {question}", max_tokens=80,
                           temperature=0.0).strip().strip('"').strip()
    except Exception:
        return question
    return out if 0 < len(out) <= 300 and NOT_FOUND not in out else question
