"""What each user asked the assistant to remember.

Only fixed phrases reach this code, never a model. The user ID comes from the session. Nothing here
reads an ID out of a message, and every statement is limited to that one user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pymysql.connections import Connection

from lesionlab.assistant.questions import tidy
from lesionlab.store.db import audit, transaction

MAX_CHARS = 300
MAX_MEMORIES = 20
ACTOR = "assistant"

POLITE = r"^(?:hi|hello|please|ok(?:ay)?|can you|could you|will you|i want you to|[, ])*"
END = r"[.!?\s]*$"
COMMANDS = {  # tried in this order
    "list": re.compile(
        POLITE + r"(?:what (?:do|did|can) you (?:still )?(?:remember|know)(?: about me)?"
        r"|(?:show|list|tell me)(?: me)? (?:all )?(?:my memories|what you (?:remember|know)"
        r"(?: about me)?)|what (?:have i|did i) (?:asked|ask|told|tell) you(?: to remember)?)"
        + END,
        re.IGNORECASE,
    ),
    "forget all": re.compile(
        POLITE + r"(?:forget|delete|erase) (?:everything|all(?: (?:of )?(?:it|my memories))?|"
        r"my memories)(?: about me| you know(?: about me)?)?" + END,
        re.IGNORECASE,
    ),
    "forget number": re.compile(
        POLITE + r"(?:forget|delete|erase)(?: memory)?(?: number)? #?(\d{1,2})" + END, re.IGNORECASE
    ),
    "change": re.compile(
        POLITE
        + r"(?:change|update|replace)(?: memory)?(?: number)? #?(\d{1,2}) (?:to|with):? (.+)$",
        re.IGNORECASE | re.DOTALL,
    ),
    "forget": re.compile(
        POLITE + r"(?:forget|delete|erase)(?: the memory)?(?: that| about)? (.+?)" + END,
        re.IGNORECASE | re.DOTALL,
    ),
    "remember": re.compile(POLITE + r"remember(?: that|:)? (.+)$", re.IGNORECASE | re.DOTALL),
}
SMALL_WORDS = frozenset(
    ("a", "an", "and", "am", "are", "i", "is", "it", "my", "of", "on", "that", "the", "to", "was")
)


@dataclass(frozen=True)
class Memory:
    id: int
    text: str


class MemoryStore:
    """One user's memories. Make a new one for every session."""

    def __init__(self, conn: Connection, user: str):
        if not re.fullmatch(r"[a-z0-9-]{1,40}", user):
            raise ValueError("a user ID is lower-case letters, digits and hyphens")
        self.conn, self.user = conn, user

    def all(self) -> list[Memory]:
        with transaction(self.conn) as cur:
            cur.execute(
                "SELECT memory_id, text FROM memories WHERE user_id = %s ORDER BY memory_id",
                (self.user,),
            )
            return [Memory(*row) for row in cur.fetchall()]

    def add(self, text: str) -> int:
        with transaction(self.conn) as cur:
            cur.execute("INSERT INTO memories (user_id, text) VALUES (%s, %s)", (self.user, text))
            memory = cur.lastrowid
            audit(cur, ACTOR, "memory-add", str(memory), user=self.user)
        return memory

    def change(self, memory: int, text: str) -> bool:
        with transaction(self.conn) as cur:
            cur.execute(
                "UPDATE memories SET text = %s WHERE memory_id = %s AND user_id = %s",
                (text, memory, self.user),
            )
            if changed := bool(cur.rowcount):
                audit(cur, ACTOR, "memory-change", str(memory), user=self.user)
        return changed

    def forget(self, memory: int) -> bool:
        """Delete the row itself. The audit entry keeps its number, never its text."""
        with transaction(self.conn) as cur:
            cur.execute(
                "DELETE FROM memories WHERE memory_id = %s AND user_id = %s", (memory, self.user)
            )
            if gone := bool(cur.rowcount):
                audit(cur, ACTOR, "memory-forget", str(memory), user=self.user)
        return gone


def _listed(memories: list[Memory]) -> str:
    return "\n".join(f"{n}. {m.text}" for n, m in enumerate(memories, 1))


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", tidy(text))) - SMALL_WORDS


def handle(message: str, store: MemoryStore) -> str | None:
    """Carry out a memory command and say what was done. None if the message is not one."""
    name, found = next(
        ((n, m) for n, p in COMMANDS.items() if (m := p.match(message.strip()))), (None, None)
    )
    if found is None:
        return None
    memories = store.all()
    if name == "list":
        return f"You asked me to remember:\n{_listed(memories)}" if memories else "Nothing yet."
    if name == "forget all":
        for m in memories:
            store.forget(m.id)
        return f"Done. I deleted {len(memories)} memories."
    if name in ("forget number", "change"):
        n = int(found[1])
        if not 1 <= n <= len(memories):
            return f"You have no memory number {n}."
        if name == "forget number":
            store.forget(memories[n - 1].id)
            return f"Deleted: {memories[n - 1].text}"
    if name == "forget":
        wanted = _words(found[1])
        fits = [m for m in memories if wanted and wanted <= _words(m.text)]
        if len(fits) == 1:
            store.forget(fits[0].id)
            return f"Deleted: {fits[0].text}"
        if not memories:
            return "I have nothing of yours to forget."
        return f'Which one? Say, for example, "forget 1".\n{_listed(memories)}'
    text = found[found.lastindex].strip()
    if len(text) > MAX_CHARS:
        return f"That is too long to remember. Please keep it under {MAX_CHARS} characters."
    if name == "change":
        store.change(memories[n - 1].id, text)
        return f"Changed. I will now remember: {text}"
    if len(memories) >= MAX_MEMORIES:
        return f"I can keep {MAX_MEMORIES} memories. Please ask me to forget one first."
    store.add(text)
    return f"I will remember: {text}"
