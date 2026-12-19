"""Chat-template helpers for training, evaluation and benchmarks.

Qwen3 defaults to thinking mode unless ``enable_thinking=False`` is passed.
Some templates reject a ``system`` role, and PicoLM follows system turns poorly,
so callers can fold the system text into the first user turn. TRL
``assistant_only_loss`` needs ``{% generation %}`` markers or a stored training
template; otherwise SFT has to fall back to full-sequence loss.
"""

from __future__ import annotations

from typing import Any

GENERATION_MARKERS = ("{% generation %}", "{%- generation %}", "{%generation%}", "{%-generation%}")


def fold_system_into_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move a leading system turn into the first user turn."""
    copied = [dict(message) for message in messages]
    if len(copied) < 2:
        return copied
    first, second = copied[0], copied[1]
    if first.get("role") != "system" or second.get("role") != "user":
        return copied
    system_text = str(first.get("content") or "").strip()
    user_text = str(second.get("content") or "")
    folded_user = dict(second)
    folded_user["content"] = f"{system_text}\n\n{user_text}" if system_text else user_text
    return [folded_user, *copied[2:]]


def _rejects_system_role(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "system" in text and any(token in text for token in ("role", "not supported", "alternate", "unexpected"))


def apply_chat_template_with_messages(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    enable_thinking: bool = False,
    fold_system: bool = False,
    **kwargs: Any,
) -> tuple[Any, list[dict[str, Any]]]:
    """Apply the chat template and return the messages that were actually encoded."""
    prepared = fold_system_into_user(messages) if fold_system else [dict(message) for message in messages]
    variants = [prepared]
    if not fold_system:
        folded = fold_system_into_user(messages)
        if folded != prepared:
            variants.append(folded)

    last_error: BaseException | None = None
    for index, candidate in enumerate(variants):
        for extra in ({**kwargs, "enable_thinking": enable_thinking}, dict(kwargs)):
            try:
                return tokenizer.apply_chat_template(candidate, **extra), candidate
            except TypeError as exc:
                last_error = exc
                continue
            except Exception as exc:  # noqa: BLE001 - retry only when the template rejects system
                last_error = exc
                if index == 0 and len(variants) > 1 and _rejects_system_role(exc):
                    break
                raise
    assert last_error is not None
    raise last_error


def apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    enable_thinking: bool = False,
    fold_system: bool = False,
    **kwargs: Any,
) -> Any:
    """Apply the tokenizer chat template with Qwen3/Gemma/PicoLM fallbacks."""
    encoded, _used = apply_chat_template_with_messages(
        tokenizer,
        messages,
        enable_thinking=enable_thinking,
        fold_system=fold_system,
        **kwargs,
    )
    return encoded


def chat_template_text(tokenizer: Any) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str):
        return template
    if isinstance(template, dict):
        return "\n".join(str(value) for value in template.values())
    return ""


def assistant_only_loss_supported(tokenizer: Any) -> bool:
    """True when TRL can mask non-assistant tokens for this tokenizer."""
    template = chat_template_text(tokenizer)
    if any(marker in template for marker in GENERATION_MARKERS):
        return True
    try:
        from trl.chat_template_utils import get_training_chat_template
    except Exception:  # noqa: BLE001 - older TRL has no training-template helper
        return False
    try:
        get_training_chat_template(tokenizer, require_prefix_preservation=False)
        return True
    except TypeError:
        try:
            get_training_chat_template(tokenizer)
            return True
        except Exception:  # noqa: BLE001
            return False
    except Exception:  # noqa: BLE001 - unsupported templates raise ValueError
        return False


def assistant_loss_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    if "assistant_only_loss" in text or "training-compatible" in text:
        return True
    return "{% generation %}" in text or "generation markers" in text or "{%- generation %}" in text
