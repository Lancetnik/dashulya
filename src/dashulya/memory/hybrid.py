"""Shared reply-block rendering and query normalization for chat search."""

# ruff: file-ignore[ambiguous-unicode-character-string] -- Russian tokenization rules are intentional language data.

import re
from collections.abc import Sequence
from datetime import UTC, datetime

from dashulya.domain.memory import MemoryInputError, OriginalMessage

_STOP_WORDS = frozenset([
    "а",
    "без",
    "был",
    "была",
    "были",
    "было",
    "бы",
    "в",
    "во",
    "все",
    "вы",
    "где",
    "для",
    "до",
    "его",
    "ее",
    "если",
    "еще",
    "за",
    "зачем",
    "и",
    "из",
    "или",
    "как",
    "какая",
    "какие",
    "какой",
    "каким",
    "кем",
    "к",
    "когда",
    "кто",
    "ли",
    "на",
    "над",
    "не",
    "него",
    "нее",
    "но",
    "о",
    "об",
    "он",
    "она",
    "они",
    "от",
    "по",
    "под",
    "при",
    "про",
    "с",
    "сам",
    "со",
    "так",
    "такой",
    "там",
    "то",
    "у",
    "уже",
    "что",
    "чтобы",
    "это",
    "эти",
    "этот",
    "я",
    "the",
    "a",
    "an",
    "and",
    "or",
    "what",
    "which",
    "who",
    "how",
    "did",
    "does",
    "is",
    "are",
    "was",
    "were",
    "of",
    "to",
    "in",
    "for",
    "on",
    "with",
    "about",
])
_RUSSIAN_ENDINGS = (
    "иями",
    "ами",
    "его",
    "ого",
    "ему",
    "ому",
    "ыми",
    "ими",
    "ией",
    "иям",
    "иях",
    "ать",
    "ять",
    "ить",
    "ешь",
    "ете",
    "или",
    "ал",
    "ла",
    "ли",
    "ло",
    "ет",
    "ют",
    "ят",
    "ым",
    "им",
    "ом",
    "ем",
    "ой",
    "ый",
    "ий",
    "ая",
    "яя",
    "ое",
    "ее",
    "ую",
    "юю",
    "ия",
    "ие",
    "ии",
    "ов",
    "ев",
    "ам",
    "ах",
    "ы",
    "и",
    "а",
    "я",
    "у",
    "ю",
    "е",
    "о",
    "ь",
)


def query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for original_token in re.findall(r"[^\W_]+", query.casefold(), flags=re.UNICODE):
        token = original_token
        if token in _STOP_WORDS or len(token) < 2:
            continue
        if re.fullmatch(r"[а-яё]+", token) and len(token) > 4:
            for ending in _RUSSIAN_ENDINGS:
                if token.endswith(ending) and len(token) - len(ending) >= 4:
                    token = token[: -len(ending)]
                    break
        if token not in terms:
            terms.append(token)
    return terms[:48]


def _time(message: OriginalMessage) -> datetime | None:
    if message.sent_at is None:
        return None
    if message.sent_at.utcoffset() is None:
        error = "Original message timestamps must include a timezone."
        raise ValueError(error)
    return message.sent_at.astimezone(UTC)


def _render(message: OriginalMessage) -> str:
    date = _time(message)
    return (
        f"[message_id={message.message_id} chat={message.collection} "
        f"date={date.isoformat() if date is not None else None} "
        f"author={message.author} ({message.username or message.author}) "
        f"user_id={message.author_id} is_bot={message.is_bot} "
        f"reply_to={message.reply_to_id}]\n{message.text}"
    )


def _blocks(originals: Sequence[OriginalMessage]) -> list[tuple[OriginalMessage, ...]]:
    by_key = {(m.collection, m.message_id): m for m in originals}
    if len(by_key) != len(originals):
        error = "Hybrid recall requires unique canonical collection/message identities."
        raise ValueError(error)
    ordered = sorted(
        originals,
        key=lambda m: (
            _time(m) or datetime.min.replace(tzinfo=UTC),
            m.collection,
            m.message_id,
        ),
    )
    blocks = []
    for message in ordered:
        current = message
        parents = []
        visited = {message.message_id}
        for _ in range(2):
            if current.reply_to_id is None or current.reply_to_id in visited:
                break
            parent = by_key.get((message.collection, current.reply_to_id))
            if parent is None:
                break
            parent_time, current_time = _time(parent), _time(current)
            if (
                parent_time is None
                or current_time is None
                or (parent_time, parent.message_id) > (current_time, current.message_id)
            ):
                break
            parents.append(parent)
            visited.add(parent.message_id)
            current = parent
        blocks.append((*reversed(parents), message))
    return blocks


def _embedding_text(block: Sequence[OriginalMessage]) -> str:
    return "\n\n".join(_render(m)[:4000] for m in block)[:12000]


def embedding_texts(originals: Sequence[OriginalMessage]) -> list[str]:
    """Exact current block payloads used as the provider cache's original-text keys."""
    return [_embedding_text(block) for block in _blocks(originals)]


def _date(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        error = "Search dates must use ISO 8601 with a timezone."
        raise MemoryInputError(error) from None
    if parsed.utcoffset() is None:
        error = "Search dates must include a timezone."
        raise MemoryInputError(error)
    return parsed.astimezone(UTC)
