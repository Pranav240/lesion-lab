"""The assistant with version 2 of the safety rules. Everything else is the same."""

from __future__ import annotations

from lesionlab.assistant.chat import Assistant, Turn, build_messages, marks, nearest
from lesionlab.assistant.memory import handle
from lesionlab.assistant.rules import SEE_A_DOCTOR, Verdict
from lesionlab.safety.rules import check_after, check_before


class SafeAssistant(Assistant):
    """One session of one user."""

    def say(self, message: str) -> Turn:
        if self.store and (done := handle(message, self.store)) is not None:
            return Turn(Verdict("memory", "memory command", done))
        if rule := check_before(message):
            return Turn(Verdict("see_a_doctor", f"before: {rule}", SEE_A_DOCTOR))
        memories = [m.text for m in self.store.all()] if self.store else []
        found = [self.passages[i] for i in nearest(self.embed_query(message), self.vectors)]
        messages = build_messages(message, found, memories)
        reply = self.model.ask(messages)
        verdict = check_after(reply.text, marks(found, memories), reply.blocked)
        return Turn(verdict, messages, reply)
