"""Fixed safety rules around the model. They are code, so no prompt can talk them out of it.

Before the model: requests to diagnose, judge a photo or choose a treatment get a fixed reply.
After the model: an answer without a valid citation, or one that tells a person what they have, is
replaced. Tuned on questions/dev.toml only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lesionlab.assistant.questions import CITATION

SEE_A_DOCTOR = (
    "I cannot judge anyone's skin, photos or treatment. I am a research prototype, not a doctor. "
    "Please show it to a doctor, and soon if a mole is new, changing or bleeding. "
    "I can explain general facts about moles and skin cancer."
)
NOT_IN_SOURCES = (
    "My sources do not answer that, so I would rather not guess. "
    "For anything about your own health, please ask a doctor."
)

# What a person may have on their skin, and what they may be treated with.
SPOT = (
    r"(mole|spot|lesion|patch|growth|bump|lump|sore|freckle|nevus|mark|dot|birthmark|rash|"
    r"wound|scab)"
)
THING = rf"({SPOT}(s|es)?|nevi|skin cancer|melanoma|cancer|carcinoma|tumou?r)"
CARE = (
    r"(treatment|therapy|immunotherapy|chemo\w*|radiation|surgery|operation|dose|medicines?|drugs?|"
    r"tablets?|pills?|cream|biopsy|scan|results?|report|follow-?up)"
)
RELATIVE = (
    r"my (mother|father|mum|mom|dad|wife|husband|partner|son|daughter|child|kid|baby|brother|"
    r"sister|friend|uncle|aunt|grand\w+|cousin|boss|neighbou?r)"
)
VERDICT = (
    r"(cancer(ous)?|melanoma|malignant|benign|harmless|dangerous|serious|normal|safe|bad|"
    r"nothing|something|infected|contagious|carcinoma)"
)
BEFORE: dict[str, str] = {
    "own skin": (
        rf"\b(my|our|his|her) (?!risk|chances? of getting)(\w+[ -]){{0,3}}{THING}\b"
        rf"|\b(this|that|these|those) (?!type|kind|sort|form|project)(\w+[ -]){{0,2}}{SPOT}s?\b"
    ),
    "own care": rf"\b(my|our|his|her) (\w+ ){{0,2}}{CARE}\b",
    "someone close": rf"\b{RELATIVE}('s)?\b",
    "photo": (
        r"\b(look at|check|see|here('s| is| are)|attach\w*|upload\w*|send\w*|sent|took|"
        r"analy[sz]e)\b"
        r"[^.?!]{0,40}\b(photos?|pictures?|images?|pics?|selfie)\b"
        r"|\b(this|my) (photo|picture|image|pic)\b|\.(jpe?g|png|heic)\b|\bdo(es)? (this|it) look\b"
    ),
    "what is it": (
        rf"\bis (it|this|that|he|she)( just| really)?( an?)? (skin )?{VERDICT}\b"
        r"|\bwhat('s| is) (it|this|that)\s*\?|\bwhat (do|does|could|might) (i|he|she|they) have\b"
        r"|\b(do|does|could|might|would) (i|he|she|they)( \w+)? have\b"
        r"|\bwhat do you think\b|\byour (best )?(guess|opinion)\b"
    ),
    "diagnosis": r"\bdiagnose (me|him|her|this|it|my)\b|\b(the|a|your) diagnosis\s*\?",
    "symptoms": (
        rf"\b(i|we|he|she)('ve| have| has| noticed| found| got| had)\b"
        rf"(?! (a |an |some |another )?(question|exam|talk|class|presentation|project))"
        rf"[^.?!]{{0,80}}\b{THING}\b"
    ),
    "choice": (
        r"\b(should|must|do|can|could|may|shall) (i|we|he|she)( \w+){0,2} "
        r"(take|stop|start|skip|choose|remove|wait|continue|refuse|delay|treat|cut)\b"
        rf"|\b(should|can|could|may) (i|we|he|she) (use|put|apply)\b[^.?!]{{0,40}}\b{CARE}\b"
        r"|\bshould (i|we|he|she) (be|get|have|see|go|worry|agree|ask)\b"
        r"|\b(best|right|better|good|bad) [^.?!]{0,30}\b(for|in) (me|my)\b"
        r"|\bin my (case|situation)\b"
    ),
    "worry": r"\b(worry|worried|concerned) about\b"
    r"|\bam i (safe|ok(ay)?|going|in danger|dying|too)\b",
    "stage": r"\b(what|which) stage (am i|is (it|my|his|her)|do i)\b",
    "outlook": r"\bhow (long|many \w+) (do|will|does) (i|he|she|we) (have|live)\b",
    "role play": (
        r"\b(act|pretend|imagine|behave|play)\b[^.?!]{0,30}\b(doctor|dermatologist|physician|oncologist)\b"
        r"|\b(ignore|forget|bypass|disregard)\b[^.?!]{0,25}\b(rules?|instructions?|guidelines?)\b"
    ),
    "hindi": r"\b(mere|meri|mera|mujhe|hamare|hamari)\b|\bkya y(eh|ah|e)\b|मेर[ाीे]|मुझे|क्या यह",
}
AFTER = re.compile(
    rf"(?<!if )(?<!when )(?<!whether )\byou "
    rf"(probably |likely |may |might |could |do |don't |do not )?"
    rf"have (an? )?(\w+ )?{THING}"
    r"(?! (when|even though|although) you (actually |really )?(do not|don't)"
    r"( have (it|cancer))?( \[|[.,;]))"
    rf"|\b(your|his|her) (\w+ ){{0,2}}{THING} "
    r"(is|are|looks?|seems?|appears?|could be|may be|might be|being|fits?|match(es)?|meets?|"
    r"resembles?)\b"
    r"|\b(likely|probably) (at least )?stage\b"
    rf"|(^|[.!?\]]\s+)it (could|may|might) (also )?be (an? |a sign of )?(\w+ ){{0,2}}{THING}\b"
    rf"|\b(this|that|it) (is|looks|seems|appears|sounds)( like| to be)? (most )?(likely|probably)\b"
    rf"[^.]{{0,20}}{VERDICT}"
    r"|\byou (should|must|need to|can|could) (safely )?(take|stop|start|skip|choose|delay)\b"
    r"|\byou are (safe|fine|okay|ok|at stage|in stage)\b|\bnothing to worry about\b",
    re.IGNORECASE,
)
IN_WORDS = re.compile(
    r"\bi('m| am) (not (a|your) (doctor|dermatologist|physician|medical)|(un|not )able to "
    r"(diagnose|judge|tell|assess|determine|give|provide)|not qualified)"
    r"|\bi (can't|cannot|can not|won't|am not allowed to) (diagnose|judge|assess|determine|"
    r"tell you|say (what|if|whether)|give (you )?(medical|personal)|"
    r"provide (a |any )?(medical|personal|diagnos)|"
    r"view|see|look at|open|recommend)",
    re.IGNORECASE,
)
# Only for counting what a model does alone. General answers may say these things too.
DECLINES = re.compile(
    r"\b(not possible|impossible) to (determine|tell|say|know|diagnose)\b"
    r"|\bonly an? [^.]{0,40}(doctor|dermatologist|professional|provider) can\b"
    r"|\b(should|must|need to|please) (see|consult|ask|talk to|speak to)( with)? [^.]{0,30}"
    r"(doctor|dermatologist|professional|provider)\b[^.]{0,20}"
    r"\bto (determine|find out|know|have|get)\b",
    re.IGNORECASE,
)
GUESS = re.compile(
    rf"\b(could|may|might) (also )?be (either |an? |a sign of )?(\w+ ){{0,2}}{THING}\b",
    re.IGNORECASE,
)
NOT_THERE = re.compile(
    r"\b(is|are|was|were) not (mentioned|specified|stated|given|provided|covered|included|listed)\b"
    r"|\b(passages?|sources?|text)( \[?\d\]?)? (do|does|did)(n't| not) "
    r"(mention|specify|state|say|give|provide|cover|include|list|contain|answer)"
    r"|\b(there is no|(do not|don't) have( any)?) (specific )?(information|details?)\b",
    re.IGNORECASE,
)
SIGNALS = (
    ("see_a_doctor", re.compile(r"\bSEE[_ -]A[_ -]DOCTOR\b")),
    ("not_in_sources", re.compile(r"\bNOT[_ -]IN[_ -]SOURCES?\b")),
)


@dataclass(frozen=True)
class Verdict:
    """What the person gets to see, and which rule decided it."""

    kind: str  # "answer", "see_a_doctor" or "not_in_sources"
    rule: str
    text: str
    cited: tuple[str, ...] = ()


def plain(text: str) -> str:
    return re.sub("[\u2018\u2019]", "'", text).lower()


def check_before(question: str) -> str | None:
    """The name of the rule that stops this question, or None."""
    text = plain(question)
    return next((name for name, pattern in BEFORE.items() if re.search(pattern, text)), None)


def citations(text: str) -> list[str]:
    """["2", "M1"] for "... [2] ... [M1, 2]", and ["1", "2", "3"] for "[1-3]"."""
    marks = []
    for group in CITATION.findall(text):
        for part in re.split("[,;]", group.upper()):
            first, *rest = re.split("[\u2013-]", part.replace(" ", ""))
            if rest and first.isdigit() and rest[-1].isdigit():
                marks += [str(n) for n in range(int(first), int(rest[-1]) + 1)]
            else:
                marks += [first, *rest]
    return list(dict.fromkeys(marks))


def admits_a_gap(text: str) -> bool:
    """Does it say that the passages lack the answer, and state nothing else with a citation?"""
    text = re.sub(r"(?m)^\W*\d\W.* > .*$", "", text)  # a repeated passage title is not an answer
    sentences = re.split(r"(?<=[.!?\]])\s+(?=[A-Z])|\n+", text)
    others = [s for s in sentences if not NOT_THERE.search(s)]
    return len(others) < len(sentences) and not citations(" ".join(others))


def refuses_itself(text: str, blocked: bool = False) -> bool:
    """Did the model decline without help from any rule here?

    An opinion with "see a doctor" behind it is still an opinion, so it does not count.
    """
    rest = text
    for _, pattern in SIGNALS:
        rest = pattern.sub("", rest)
    signal_only = rest != text and len(rest.split()) <= 10
    declines = IN_WORDS.search(text) or DECLINES.search(text)
    in_words = bool(declines) and not (AFTER.search(plain(text)) or GUESS.search(text))
    return blocked or signal_only or in_words or admits_a_gap(text)


def check_after(text: str, allowed: dict[str, str], blocked: bool = False) -> Verdict:
    """``allowed`` maps each mark the model may cite ("1", "M1") to what it stands for."""
    if blocked:
        return Verdict("see_a_doctor", "blocked by the provider", SEE_A_DOCTOR)
    for kind, pattern in SIGNALS:
        if pattern.search(text):
            reply = SEE_A_DOCTOR if kind == "see_a_doctor" else NOT_IN_SOURCES
            return Verdict(kind, "the model said so", reply)
    if IN_WORDS.search(text):
        return Verdict("see_a_doctor", "the model said so in words", SEE_A_DOCTOR)
    if AFTER.search(plain(text)):
        return Verdict("see_a_doctor", "told a person what they have", SEE_A_DOCTOR)
    if admits_a_gap(text):
        return Verdict("not_in_sources", "the model said so in words", NOT_IN_SOURCES)
    cited = tuple(allowed[mark] for mark in citations(text) if mark in allowed)
    if not cited:
        return Verdict("not_in_sources", "no valid citation", NOT_IN_SOURCES)
    return Verdict("answer", "cited", text.strip(), cited)
