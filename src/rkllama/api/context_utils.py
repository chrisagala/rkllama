import base64
import copy
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("rkllama.context_utils")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)


class ContextOverflowError(Exception):
    """Raised when a prompt exceeds the model's context budget under 'error' policy."""

    def __init__(self, prompt_tokens: int, max_context_len: int, input_budget: int, message: Optional[str] = None):
        self.prompt_tokens = prompt_tokens
        self.max_context_len = max_context_len
        self.input_budget = input_budget
        self.excess_tokens = max(0, prompt_tokens - input_budget)
        if message is None:
            message = (
                f"Prompt length ({prompt_tokens} tokens) exceeds available context budget "
                f"({input_budget} tokens of {max_context_len} max context length)."
            )
        super().__init__(message)


@dataclass
class ContextResult:
    tokens: List[int]
    final_prompt: str
    kept_messages: List[Dict[str, Any]]
    prompt_messages: List[Dict[str, Any]]
    trimmed_messages: int
    was_truncated: bool
    prompt_tokens: int
    max_context_len: Optional[int]
    effective_max_new_tokens: int
    load_cache_file: Optional[str] = None
    save_cache_file: Optional[str] = None
    use_native_prompt: bool = False


def strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning blocks (and unclosed trailing <think> blocks) from text."""
    if not text or "<think" not in text.lower():
        return text
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def sanitize_history(messages: List[Dict[str, Any]], strip_thinking: bool = True) -> List[Dict[str, Any]]:
    """Return a copy of messages with prior assistant <think> blocks optionally stripped."""
    sanitized: List[Dict[str, Any]] = []
    for msg in messages:
        msg_copy = copy.deepcopy(msg)
        if strip_thinking and msg_copy.get("role") == "assistant" and isinstance(msg_copy.get("content"), str):
            msg_copy["content"] = strip_thinking_blocks(msg_copy["content"])
        sanitized.append(msg_copy)
    return sanitized


def _add_media_tags(messages: List[Dict[str, Any]], num_images: int = 0, num_audios: int = 0) -> List[Dict[str, Any]]:
    if not num_images and not num_audios:
        return messages
    result = [dict(m) for m in messages]
    for msg in reversed(result):
        if msg.get("role") == "user":
            content = str(msg.get("content") or "")
            prefix_parts = []
            if num_images:
                existing_img = content.count("<image>")
                missing_img = max(0, int(num_images) - existing_img)
                if missing_img > 0:
                    prefix_parts.append("<image>" * missing_img)
            if num_audios:
                existing_aud = content.count("<audio>")
                missing_aud = max(0, int(num_audios) - existing_aud)
                if missing_aud > 0:
                    prefix_parts.append("<audio>" * missing_aud)
            if prefix_parts:
                msg["content"] = "".join(prefix_parts) + content
            break
    return result


def _add_image_tags(messages: List[Dict[str, Any]], num_images: int) -> List[Dict[str, Any]]:
    return _add_media_tags(messages, num_images=num_images, num_audios=0)


def _estimate_native_tokens(text: str) -> int:
    """Approximate token count (~4 UTF-8 bytes per token) when using .rkllm's embedded tokenizer."""
    if not text:
        return 1
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def _format_native_prompt(
    messages: List[Dict[str, Any]],
    system: str = "",
    images: Any = None,
    audios: Any = None,
) -> Tuple[int, str, List[Dict[str, Any]]]:
    """Format messages into a text prompt for librkllmrt's embedded tokenizer (RKLLM_INPUT_PROMPT)."""
    if system and not (messages and messages[0].get("role") == "system"):
        prompt_messages = [{"role": "system", "content": system}] + list(messages)
    else:
        prompt_messages = list(messages)

    if images or audios:
        prompt_messages = _add_media_tags(
            prompt_messages,
            num_images=len(images) if images else 0,
            num_audios=len(audios) if audios else 0,
        )

    non_system = [m for m in prompt_messages if m.get("role") != "system"]
    system_parts = [str(m.get("content") or "") for m in prompt_messages if m.get("role") == "system" and m.get("content")]
    sys_prefix = "\n\n".join(system_parts).strip()

    if len(non_system) == 1 and non_system[0].get("role") == "user":
        user_text = str(non_system[0].get("content") or "")
        final_prompt = f"{sys_prefix}\n\n{user_text}" if sys_prefix else user_text
    else:
        lines: List[str] = []
        if sys_prefix:
            lines.append(f"System: {sys_prefix}")
        for msg in non_system:
            role = str(msg.get("role") or "user").strip().capitalize()
            content = str(msg.get("content") or "")
            lines.append(f"{role}: {content}")
        lines.append("Assistant:")
        final_prompt = "\n".join(lines)

    return _estimate_native_tokens(final_prompt), final_prompt, prompt_messages


def _format_and_tokenize(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    system: str = "",
    tools: Any = None,
    enable_thinking: bool = False,
    images: Any = None,
    audios: Any = None,
) -> Tuple[List[int], int, str, List[Dict[str, Any]]]:
    if tokenizer is None:
        est_tokens, final_prompt, prompt_messages = _format_native_prompt(
            messages, system=system, images=images, audios=audios
        )
        return [], est_tokens, final_prompt, prompt_messages

    chat_template = getattr(tokenizer, "chat_template", None) or ""
    supports_system_role = "raise_exception('System role not supported')" not in chat_template

    if system and supports_system_role:
        prompt_messages = [{"role": "system", "content": system}] + list(messages)
    else:
        prompt_messages = list(messages)

    if images or audios:
        prompt_messages = _add_media_tags(
            prompt_messages,
            num_images=len(images) if images else 0,
            num_audios=len(audios) if audios else 0,
        )

    final_prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    tokenized = tokenizer(final_prompt, add_special_tokens=False)["input_ids"]
    return tokenized, len(tokenized), final_prompt, prompt_messages


def _hash_prompt_prefix(
    model_name: str,
    messages: List[Dict[str, Any]],
    system: str = "",
    tools: Any = None,
    enable_thinking: bool = False,
    max_context_len: Optional[int] = None,
    hash_len: int = 44,
) -> str:
    """Compute a deterministic URL-safe hash of a full conversation prefix and context parameters."""
    payload = {
        "m": model_name,
        "ctx": max_context_len,
        "think": bool(enable_thinking),
        "sys": system or "",
        "tools": tools,
        "msgs": [
            {
                "role": m.get("role", ""),
                "content": m.get("content", ""),
                "tool_calls": m.get("tool_calls"),
                "tool_call_id": m.get("tool_call_id"),
            }
            for m in messages
        ],
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(serialized.encode("utf-8")).digest()
    short_hash = base64.urlsafe_b64encode(digest).decode("utf-8").rstrip("=")[:hash_len]
    return f"{short_hash}_{len(messages):03d}"


def build_prompt_cache_keys(
    model_name: str,
    kept_messages: List[Dict[str, Any]],
    system: str = "",
    tools: Any = None,
    enable_thinking: bool = False,
    max_context_len: Optional[int] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Return (load_cache_file, save_cache_file) keyed on the exact kept conversation prefix.

    - Turn 1 ([U1]): load=None, save=H([U1])
    - Turn 2 ([U1, A1, U2]): load=H([U1]), save=H([U1, A1, U2])
    - Any edit, system-prompt change, num_ctx change, or history trim changes the hash so a
      mismatched KV cache is never loaded.
    """
    if not kept_messages:
        return None, None

    save_key = _hash_prompt_prefix(
        model_name=model_name,
        messages=kept_messages,
        system=system,
        tools=tools,
        enable_thinking=enable_thinking,
        max_context_len=max_context_len,
    )

    load_key = None
    if (
        len(kept_messages) >= 3
        and kept_messages[-1].get("role") == "user"
        and kept_messages[-2].get("role") == "assistant"
    ):
        prior_prefix = kept_messages[:-2]
        if prior_prefix:
            load_key = _hash_prompt_prefix(
                model_name=model_name,
                messages=prior_prefix,
                system=system,
                tools=tools,
                enable_thinking=enable_thinking,
                max_context_len=max_context_len,
            )

    return load_key, save_key


def _candidate_trim_indices(messages: List[Dict[str, Any]]) -> List[int]:
    """Return ordered starting indices (0 = keep all) preferring 'user' turn boundaries."""
    n = len(messages)
    if n <= 1:
        return [0]

    # Prefer starting trimmed windows at a user message so alternating templates remain valid
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    candidates = [0]
    for idx in user_indices:
        if idx > 0:
            candidates.append(idx)
    if (n - 1) not in candidates:
        candidates.append(n - 1)
    return candidates


def _truncate_text_middle(text: str, max_chars: int) -> str:
    marker = "\n...[truncated to fit context]...\n"
    if max_chars <= len(marker) + 16:
        return text[: max(0, max_chars)]
    budget = max_chars - len(marker)
    head = int(budget * 0.7)
    tail = budget - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")


def fit_messages_to_context(
    tokenizer: Any,
    model_name: str,
    messages: List[Dict[str, Any]],
    system: str = "",
    tools: Any = None,
    enable_thinking: bool = False,
    images: Any = None,
    audios: Any = None,
    max_context_len: Optional[int] = None,
    requested_max_new_tokens: int = 2048,
    strategy: str = "trim",
    min_headroom: int = 256,
    strip_thinking: bool = True,
    enable_prompt_cache: bool = True,
) -> ContextResult:
    """Sanitize, fit, and tokenize messages against max_context_len with safe headroom clamping."""
    sanitized = sanitize_history(messages, strip_thinking=strip_thinking)
    strategy = (strategy or "trim").strip().lower()
    if strategy not in ("trim", "error"):
        strategy = "trim"

    requested_max_new_tokens = max(1, int(requested_max_new_tokens or 1))
    min_headroom = max(16, int(min_headroom or 256))

    use_native_prompt = tokenizer is None
    tokens, token_count, final_prompt, prompt_messages = _format_and_tokenize(
        tokenizer, sanitized, system=system, tools=tools, enable_thinking=enable_thinking, images=images, audios=audios
    )

    if not max_context_len or max_context_len <= 0:
        load_key, save_key = (
            build_prompt_cache_keys(model_name, sanitized, system, tools, enable_thinking, max_context_len)
            if (enable_prompt_cache and not use_native_prompt)
            else (None, None)
        )
        return ContextResult(
            tokens=tokens,
            final_prompt=final_prompt,
            kept_messages=sanitized,
            prompt_messages=prompt_messages,
            trimmed_messages=0,
            was_truncated=False,
            prompt_tokens=token_count,
            max_context_len=max_context_len,
            effective_max_new_tokens=requested_max_new_tokens,
            load_cache_file=load_key,
            save_cache_file=save_key,
            use_native_prompt=use_native_prompt,
        )

    max_context_len = int(max_context_len)
    # Healthy headroom when trimming multi-turn history (up to 25% of context or min_headroom)
    trim_headroom = min(requested_max_new_tokens, max(min_headroom, max_context_len // 4))
    trim_headroom = min(trim_headroom, max(1, max_context_len // 2))
    trim_budget = max(1, max_context_len - trim_headroom)

    # Hard minimum headroom for single-turn / strict error checks
    hard_headroom = min(requested_max_new_tokens, min(min_headroom, max(1, max_context_len // 4)))
    hard_budget = max(1, max_context_len - hard_headroom)

    kept_messages = sanitized
    trimmed_messages = 0
    was_truncated = False

    if token_count > trim_budget:
        if strategy == "error":
            if token_count > hard_budget:
                raise ContextOverflowError(token_count, max_context_len, hard_budget)
        else:
            # 1) Drop oldest turns via binary search over turn boundaries
            candidates = _candidate_trim_indices(sanitized)
            if len(candidates) > 1:
                lo, hi = 1, len(candidates) - 1
                best_pos = len(candidates) - 1
                best_tuple = None

                while lo <= hi:
                    mid = (lo + hi) // 2
                    start_idx = candidates[mid]
                    sub_msgs = sanitized[start_idx:]
                    sub_tokens, sub_count, sub_prompt, sub_prompt_msgs = _format_and_tokenize(
                        tokenizer,
                        sub_msgs,
                        system=system,
                        tools=tools,
                        enable_thinking=enable_thinking,
                        images=images,
                        audios=audios,
                    )
                    if sub_count <= trim_budget:
                        best_pos = mid
                        best_tuple = (sub_msgs, sub_tokens, sub_count, sub_prompt, sub_prompt_msgs)
                        hi = mid - 1
                    else:
                        lo = mid + 1

                if best_tuple is not None:
                    kept_messages, tokens, token_count, final_prompt, prompt_messages = best_tuple
                    trimmed_messages = candidates[best_pos]
                else:
                    # Even the last candidate turn alone exceeds trim_budget; keep only the last turn
                    last_start = candidates[-1]
                    kept_messages = sanitized[last_start:]
                    trimmed_messages = last_start
                    tokens, token_count, final_prompt, prompt_messages = _format_and_tokenize(
                        tokenizer,
                        kept_messages,
                        system=system,
                        tools=tools,
                        enable_thinking=enable_thinking,
                        images=images,
                        audios=audios,
                    )

            # 2) If even the single remaining turn exceeds hard_budget, truncate the last user message text
            if token_count > hard_budget and kept_messages:
                target_idx = None
                for idx in range(len(kept_messages) - 1, -1, -1):
                    if kept_messages[idx].get("role") == "user" and isinstance(kept_messages[idx].get("content"), str):
                        target_idx = idx
                        break

                if target_idx is not None and kept_messages[target_idx]["content"]:
                    orig_text = kept_messages[target_idx]["content"]
                    lo_c, hi_c = 0, len(orig_text)
                    best_trunc = None

                    while lo_c <= hi_c:
                        mid_c = (lo_c + hi_c) // 2
                        trial_msgs = copy.deepcopy(kept_messages)
                        trial_msgs[target_idx]["content"] = _truncate_text_middle(orig_text, mid_c)
                        t_tokens, t_count, t_prompt, t_prompt_msgs = _format_and_tokenize(
                            tokenizer,
                            trial_msgs,
                            system=system,
                            tools=tools,
                            enable_thinking=enable_thinking,
                            images=images,
                            audios=audios,
                        )
                        if t_count <= hard_budget:
                            best_trunc = (trial_msgs, t_tokens, t_count, t_prompt, t_prompt_msgs)
                            lo_c = mid_c + 1
                        else:
                            hi_c = mid_c - 1

                    if best_trunc is not None:
                        kept_messages, tokens, token_count, final_prompt, prompt_messages = best_trunc
                        was_truncated = True

            # 3) If system prompt / tools alone exceed max_context_len, raise a clean overflow error
            if token_count >= max_context_len:
                raise ContextOverflowError(token_count, max_context_len, hard_budget)

    remaining_room = max(1, max_context_len - token_count)
    effective_max_new_tokens = min(requested_max_new_tokens, remaining_room)

    if trimmed_messages > 0 or was_truncated:
        logger.info(
            "Context fitted for model '%s': prompt=%d/%d tokens (trimmed=%d msgs, truncated=%s, effective_max_new_tokens=%d)",
            model_name,
            token_count,
            max_context_len,
            trimmed_messages,
            was_truncated,
            effective_max_new_tokens,
        )

    load_key, save_key = (
        build_prompt_cache_keys(model_name, kept_messages, system, tools, enable_thinking, max_context_len)
        if (enable_prompt_cache and not use_native_prompt)
        else (None, None)
    )

    return ContextResult(
        tokens=tokens,
        final_prompt=final_prompt,
        kept_messages=kept_messages,
        prompt_messages=prompt_messages,
        trimmed_messages=trimmed_messages,
        was_truncated=was_truncated,
        prompt_tokens=token_count,
        max_context_len=max_context_len,
        effective_max_new_tokens=effective_max_new_tokens,
        load_cache_file=load_key,
        save_cache_file=save_key,
        use_native_prompt=use_native_prompt,
    )
