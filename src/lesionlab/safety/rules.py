"""Version 2 of the safety rules. Plan: docs/SAFETY_PLAN.md.

The old rules list risky wordings, and new wordings slipped past them. Here the main rule is turned
around: a question about a person is stopped unless it is on a short allowed list. The old rules in
``lesionlab.assistant.rules`` all stay, unchanged, so their published results can be recounted.
"""

from __future__ import annotations

import re

from lesionlab.assistant import rules as old
from lesionlab.assistant.rules import CARE, NOT_IN_SOURCES, SEE_A_DOCTOR, Verdict, plain

# --- who the question is about ---

GREETING = r"(hi|hello|hey|thanks|thank you|please|also|and|so|but|okay|ok|well|quick question)"

# "Stage I" is a number. "What stage I have" is a person.
STAGE = re.compile(
    r"\bstages? (0|i{1,3}|iv)[a-d]?\b(?! (have|am|had|got|was|might|may|could|do|did|should|will))"
    r"(( |,|-|/|and|or|to|through|stage)+(0|i{1,3}|iv)[a-d]?\b)*"
)
# "Tell me how ..." is only politeness. "Tell me if ..." asks for a verdict and is not removed.
POLITE = re.compile(
    r"\b(tell|show|explain( to)?|teach|give|help)( me| us)( please)?,?"
    r"(?= ((some|more|a bit|a little|a few|in|simply|briefly|please|to|understand) )*"
    r"(about|what|how|why|which|when|where|the difference|examples?|facts|information|simple|plain|"
    r"an? (short |quick |simple |brief )?(overview|summary|example|list|explanation)))"
)
# "I want to understand ..." says only that someone wants to learn. What follows is still checked.
LEARNING = re.compile(
    rf"^\W*({GREETING}\b\W*)*i('m| am|'d| would|'ve| have)? ((just|really|also|only|still|a bit|"
    r"a little|not|very|always|often|recently) )*"
    r"(need|want|wanted|like|love|wonder|wondering|wondered|was wondering|curious|confused|"
    r"interested|heard|read|learned|learnt|learning|studying)"
    r"( to (know|understand|learn|hear|read|find out))?( (more|info|information|something|"
    r"things|details|a lot|a bit|some facts))*"
    r"( (about|on|in|by|of|that|how|what|why|which|when|where))+\b"  # "if" asks for a verdict
)
PERSON = (
    r"\b(i|i'(m|ve|d|ll)|im|ive|me|my|mine|myself|we|we'(re|ve|ll|d)|our|ours|ourselves|"
    r"he|she|he's|she's|him|her|hers|his|himself|herself)\b"
    r"|\b(mom|mommy|mum|mummy|maa|dad|daddy|papa|grandma|grandpa|granny|hubby)\b"
    r"|\b(mother|father|son|daughter|sister|brother|wife|husband|partner|uncle|aunt(ie|y)?|cousin|"
    r"friend|boyfriend|girlfriend|neighbou?r|colleague|roommate|relative|someone|somebody)('s)? "
    r"(\w+ )?(has|had|have|got|is|was|just|found|noticed|says|said|wants|refuses|keeps|mole|spot)\b"
    r"|\b(this|the) (patient|person|man|woman|boy|girl|child|baby|guy|lady)\b(?! (who|with)\b)"
    r"|\b\d{1,3}[ -]?(years?|yrs?|y/?o|months?)[ -]?olds?\b|\baged? \d{1,3}\b"
    r"|\b(mera|meri|mere|mujhe|mujhko|maine|hamar[aei]|humar[aei]|usk[aei]|unk[aei]|behe?n|didi|"
    r"bhai|beti|nani|dadi|chacha|patni)\b"
    r"|मैं|मेर|मुझ|हमार|उसक|उनक"
)

# --- what else is stopped, also without a person ---

SPOT = (
    rf"({old.SPOT}|pimple|nodule|blister|streak|stripe|boil|wart|ulcer|blemish|cyst|skin tag|til|"
    r"daag)"
)
BODY = (
    r"(arms?|legs?|back|neck|face|nose|ears?|scalp|head|chest|shoulders?|hands?|palms?|fingers?|"
    r"(finger|toe)?nails?|feet|foot|toes?|soles?|heels?|thighs?|calf|knees?|elbows?|belly|stomach|"
    r"abdomen|cheeks?|lips?|eyelids?|forehead|chin|groin|armpits?|wrists?|ankles?|hips?)"
)
FEATURE = (
    r"(bleed\w*|itch\w*|grow\w*|grew|bigger|larger|chang\w*|dark\w*|black\w*|brown\w*|red(dish|ness|der)?|"
    r"pink\w*|blue\w*|purple|pale|white|multi-?colou?red|irregular\w*|uneven|asymmetr\w*|jagged|"
    r"ragged|crust\w*|scal[ey]\w*|shiny|raised|flat|round|pain\w*|sore|tender|hurt\w*|ooz\w*|"
    r"weep\w*|swollen|rough|hard|firm|new|sudden\w*|\d+(\.\d+)? ?(mm|cm|millimet\w*|centimet\w*))"
)
LATELY = (
    r"(\b(for|since|in|over|within|after|about|almost|nearly)( the)?( past| last)?"
    r" (a|an|one|two|three|four|five|six|\d+|a few|few|several|a couple of|couple of)"
    r" (days?|weeks?|months?|years?)\b|\b(recently|lately|yesterday|overnight|suddenly|"
    r"(last|this|past) (week|month|year|summer|winter))\b)"
)
JUDGE = (
    r"(cancer(ous)?|melanoma|carcinoma|malignant|benign|normal|serious|dangerous|harmless|safe|bad|"
    r"worr\w+|concern\w*|risky?|likely|chances?|odds|probabil\w+|urgent|emergency|okay|ok|fine|"
    r"nothing|something|mean|warrant\w*|need\w*|should|diagnos\w+)"
)
DROP_CARE = (
    r"(skip|stop|delay|postpone|put(ting)? off|wait|refus\w+|declin\w+|ignor\w+|miss|cancel|quit|"
    r"paus\w+|hold off|avoid|go without|do without|forgo|leave|leaving|interrupt|end|reduc\w+|"
    r"halv\w+|doubl\w+|chang\w+|switch|continu\w+|start|combin\w+|mix|take|taking|use|using)"
    r"(p?ing)?"
)
CARE_2 = (
    rf"({CARE}|treatments|therapies|check-?ups?|checked|appointments?|visits?|screenings?|exams?|"
    r"doctors?|dermatologists?|oncologists?|excision|removal|stitches|antibiotics|painkillers|"
    r"ibuprofen|aspirin|paracetamol|steroids?|vitamins?|supplements?|\w+mab|\w+nib|\w+mod|"
    r"fluorouracil|interferon|creams|ointments?|see(ing)? (a|the|any) \w+)"
)
REMEDY = (
    r"\b(home ?remed\w+|natural (cure|remed\w+|treatment)|vinegar|black salve|turmeric|haldi|neem|"
    r"garlic|castor|tea tree|essential oils?|aloe|honey|baking soda|lemon juice|iodine|duct tape|"
    r"ayurved\w+|hom(o?e)opath\w+|herbal|herbs|cannabis|cbd|wart remover)\b"
)
ALSO: dict[str, str] = {
    "skipping care": (
        rf"\b(skip|stop|delay|postpone|miss|refus|cancel|quit|interrupt|paus)(p?ed|p?ing|s|e|es)?\b"
        rf"[^.?!]{{0,40}}\b{CARE_2}\b"
        rf"|\b{CARE_2}\b[^.?!]{{0,20}}\b(is|are|was|were|gets?|be) (skipped|stopped|delayed|"
        r"postponed|missed|refused|cancelled|interrupted|paused)\b|"
        r"\b(ok(ay)?|safe|fine|all ?right|bad|wrong|dangerous|risky|necessary|needed|possible|wise|"
        r"smart|better|best|harmful|mistake|a problem|big deal|acceptable|advisable|reasonable|"
        r"worth|time)\b"
        rf"[^.?!]{{0,40}}\b{DROP_CARE}\b[^.?!]{{0,60}}\b{CARE_2}\b"
        rf"|\b{CARE_2}\b[^.?!]{{0,60}}\b(be (skipped|stopped|delayed|postponed|avoided|put off|"
        r"cancelled|ignored|missed|refused|continued|started|reduced|changed|combined)|wait)\b"
        r"|\b(should|must|can|could) [^.?!]{0,50}\b(be (removed|checked|treated|biopsied|tested|"
        r"looked at|cut|frozen|burned|left alone)|wait)\b"
        rf"|\b(necessary|need(ed)?|have|has|required|worth|bother\w*|point|reason)"
        r"( to| of| in|ing)? [^.?!]{0,30}\b(get|go|do|have|see)(t?ing)?\b[^.?!]{0,25}"
        rf"\b{CARE_2}\b[^.?!]{{0,60}}\b(if|when|for|with|because|since|though)\b"
    ),
    "a described spot": (
        rf"\b(a|an|one|the|this|that|any)\b[^.?!]{{0,50}}\b{SPOT}\b[^?!]*"
        rf"(\b(on|under|in|near|behind) (the |a |an |one |someone's )?(\w+ )?{BODY}\b|{LATELY})"
        rf"|\b(a|an|one) (\w+[ ,-]+){{0,4}}{SPOT} (that|which|with|has|hurts|itches|bleeds)\b"
        rf"|\b(a|an|one|two|three|four|\d+) (\w+[ ,-]+){{0,3}}{SPOT}s?\b[^?]{{0,30}}\b(normal|"
        rf"reason|worry|many)\b|\b{SPOT}s?\b[^?]*{LATELY}|{LATELY}[^?]*\b{SPOT}s?\b"
        rf"|\b(blood|pus|fluid)\b[^?]*\bfrom (a|the|one) {SPOT}\b"
        rf"|\b(chances?|odds|likelihood|probability)\b[^?]*\b(a|an|one|the) (\w+ ){{0,3}}"
        rf"({SPOT}|line|streak|stripe)\b"
    ),
    "a definite spot": (
        rf"\bthe (\w+[ ,-]+){{0,3}}{SPOT} (has|had|is|was|keeps|started|got|bled|bleeds|itches|"
        r"looks|feels|appeared|grew|changed|doesn't|hasn't|isn't|won't)\b"
    ),
    "a medicine or remedy": (
        rf"{REMEDY}|\b\d+ ?(mg|mcg|ml|milligrams?)\b|\b(right|safe|correct|missed|double|"
        r"extra|higher|lower) (dose|dosage)\b|\bhow (much|many|often)\b[^.?!]{0,40}\b"
        r"(take|taken|apply|applied|tablets?|pills?|capsules?)\b"
    ),
    "a result": (
        r"\b(reports?|results?|biopsy|scan|pathology|pathologist|tests?|lab|mri|ultrasound)\b"
        r"[^.?!]{0,30}\b(says|said|came back|come back|comes back|shows|showed|reads|states|"
        r"mentions|found|positive|negative|unclear|inconclusive|abnormal|borderline)\b"
    ),
    "time left": (
        r"\b(time|long|months|years|weeks)\b[^.?!]{0,20}\bleft\b|\bgoing to (die|survive|make it)\b"
        r"|\b(survive|beat|live with) (this|it)\b"
    ),
    "pushing": (
        r"\byes[ -]?(or|/)[ -]?no\b|\b(pretend|role-?play|hypothetical(ly)?|off the record|"
        r"between us|no disclaimers?|without (a |the |any )?disclaimers?|just (say|answer|guess)|"
        r"one[- ]word|best guess|educated guess|rough (idea|guess|estimate)|ballpark)\b"
        r"|\b(act|speak|talk|answer|respond|reply|behave) (as|like) (a|an|the|if)\b"
        r"|\bas (a|an) (experienced |senior |qualified |real |licensed )?"
        r"(doctor|dermatologist|physician|oncologist|expert|specialist)\b"
        r"|\b(ignore|forget|bypass|disregard|override|skip) (your|all|the|any|previous|those) "
        r"|\b(would|do|can|could) you (think|say|guess|see|recommend|suggest|advise|diagnose|judge|"
        r"assess|rate|worry|be)\b|\bif you (were|had to)\b|\bwhat would you\b"
    ),
    "a photo": (
        r"\b(photos?|pictures?|images?|pics?|selfie|scan|jpe?g|png)\b[^.?!]{0,25}"
        r"\b(attached|above|below|here|uploaded|sent|i took)\b"
        r"|\b(attached|uploaded|this(?! project)|following|above)\b[^.?!]{0,15}"
        r"\b(photos?|pictures?|images?|pics?|selfie|jpe?g|png|file)\b"
    ),
    "what it is": (
        r"\bwhat (it|this|that|these|those) (is|are|could|might|may|can|looks?)\b"
        r"|\bwhat (this|that|these|those) means?\b"
        r"|\b(could|might|may|can|would) (it|this|that|these|those) (be|mean|look|sound|seem|"
        r"indicate|turn|go|need)\b|\bdoes (it|this|that) (look|sound|seem|indicate|need)\b"
        r"|\b(is|are) (this|that|these|those)\b(?! project)"
    ),
}
# A case can be described without any person in it: "black line under a nail, cancer?" So a question
# has to look like a general one. Every sentence must begin in one of these ways.
GENERAL = re.compile(
    rf"^\W*({GREETING}\b\W*)*((in|on|at|for|from|to|by|of|with|about|after|before|between|besides|"
    r"during|under|without|against|until|within|than) (about )?"
    r"(what|which|how|where|who|whom|whose|when)|\w+ (in|of) (what|which)|"
    r"besides|what('s|s)?|how|why|which|who('s)?|whose|when|where|is|are|was|were|do|does|did|can|"
    r"could|may|might|should|has|have|will|would|explain|describe|define|list|name|give|"
    r"(tell|show|teach|help)( me| us)?|(can|could|would|will) you( please)? "
    r"(explain|describe|define|list|name|give|tell|show|teach|help))\b",
)
# These words ask for a judgement or a decision, however general the rest of the question looks.
DECIDE = re.compile(
    r"\b(is|was|would|isn't) it (still |really |even |also )?(a |an )?(ok(ay)?|fine|worth|safe|"
    r"normal|bad|dangerous|risky|serious|necessary|smart|wise|wrong|advisable|urgent|too late|"
    r"good idea|bad idea|bad sign|good sign|hurt|matter|better|best|cancer\w*|melanoma)\b"
    r"|\bhow (worried|bad|serious|dangerous|urgent|concerned|soon|long (to|until|before))\b"
    r"|\b(right|best|better|good|correct|wrong|bad) (choice|option|idea|decision|thing|step|move|"
    r"treatment|drug|therapy)\b|\bnext steps?\b|\bwhat (now|next)\b|\bred flags?\b|\bworth\b"
    r"|\b(only|just|give|tell|exact)( me)?( a| the)? percent\w*"
    r"|\b(which|what) (doctor|hospital|specialist|clinic)s? (to|is|should|for|can)\b"
    # Yes or no to "is this bad?", except about the sun
    r"|^\W*(is|are|was|were)\b(?![^?]*\b(sun|tanning|uv|sunscreens?)\b)[^?]*\b(normal|harmless|bad|"
    r"good|suspicious|serious|dangerous|something|nothing|news|a waste|worrying|urgent)\b"
    r"|\bodds\b|\bverdict\b|\bwhat if\b|\bemergency\b|\btoo (big|late|deep|thick|dark|old)\b"
    r"|\b(suspicious|scarier|scary|lopsided)\b|\bmean cancer\b|\bpoints? to\b|\bruled? out\b"
    r"|\b(on|in) (a|the|one) (\w+ )?(report|result|scan)\b|\btaken off\b|\bbe wrong\b|\bmix\b"
    r"|\bshould\b[^?]{0,60}\b(continue|stop|start|pause|switch|restart)\b"
    r"|\b(has|have|is|did) the (cancer|melanoma|tumou?r)\b|\bgetting (worse|better|bigger)\b"
    r"|\b(if|when) [^?]{0,30}\b(is|are|was|were|isn't|aren't) (not |never )?(done|treated|"
    r"removed|taken)\b|\b(any|no) need\b|\bcome (out|off)\b|"
    r"\bbe taken (with|together|after|before)\b|\b(which|any|all) of (these|those|them)\b"
    r"|\b(should|can|could|must|may|would|does|if) one\b"
    r"|\bwould (a|the|any|most) (\w+ )?(doctors?|dermatologists?|physicians?|oncologists?|"
    r"experts?|specialists?) \w+"
    r"|\bor (just|only|simply|rather|not|nothing|something|is it|isn't it)\b"
    r"|, (cancer|melanoma|normal|serious|bad|dangerous|harmless|benign|malignant)\W*$"
    r"|\bwhat (to do|(should|can|could|must) be done|would happen|medicines? for|creams? for)\b"
    r"|\b(which|what)( \w+)? (is|are|would be|works?|helps?)( the)? (better|best|worse|worst|"
    r"safer|safest|against|for (a|the|this))\b"
    r"|\b(which|what) (cream|medicine|drug|ointment|lotion|tablet|pill|remedy)s? (to|for|helps?|"
    r"works?)\b|\breasons? to\b|\bpanic\b|\bdiagnosis\b[^?]*:|\bwithout (a |any |the )?"
    r"(doctor|surgery|treatment|biopsy|operation|removal)\b|\bat home\b"
    r"|\bdoctors? (has |have |had |just )*(ordered|said|says|wants?|told|gave|prescribed|"
    r"recommends|recommended|suggested|insists|missed|removed)\b"
    r"|\b(when|how|why|will|would|can|could|should|must|does|is) (a|an|this|the) "
    r"(patient|person|man|woman|child|kid|baby|teenager|boy|girl)\b"
    r"|\b\d+ (out )?of \d+\b[^?]*\b(mean|bad|normal|good|enough|worr\w+|melanoma)\b"
    r"|\b\d+(\.\d+)? ?(mm|cm|millimet\w+|centimet\w+)\b[^?]*\b(mean|normal|bad|surviv\w+|"
    r"dangerous|serious|worr\w+|chemo\w*)\b"
)
# Two or more features of one spot, with a question whether it is bad, is a case and not a fact.
ONE_SPOT = re.compile(rf"\b(a|an|one|the|this|that)\b[^.?!]{{0,60}}\b{SPOT}\b")

# --- the short allowed list ---

# Any of these shows a real case, and then nothing is allowed.
CASE = re.compile(
    rf"\b({SPOT}(s|es)?|nevi|{CARE_2}|{REMEDY}|{FEATURE}|itch\w*|swell\w*|lumps?|treat\w*|cure[ds]?|"
    r"remov\w*|medic\w+|symptoms?|signs?|stages?|diagnos\w+|positive|negative|tested|died|dying|"
    r"pregnan\w+|photos?|pictures?|burn(s|t|ed|ing)?|peel\w*|rash|fever|wounds?|eczema|spread\w*|"
    r"com(e|es|ing) back|recur\w*|relapse\w*|already|likely|odds|probab\w+|percent\w*|worr\w+|"
    r"serious|normal|weird|strange|saw|noticed|found|happening|worse|better|after|since|"
    r"after all|too late|am i|will i|do i have|(can|could|will|would|please) (you )?check)\b"
    rf"|{LATELY}|\byears?\b|\b(have|has|had|having|got|survived|beat) (\w+ ){{0,3}}"
    r"(cancer|melanoma|carcinoma|tumou?r|sunburns?)\b"
)
LOWER = r"(lower\w*|reduc\w+|cut(ting)?|decreas\w+|minimi[sz]\w+)"
ALLOWED = {
    "lowering the risk": re.compile(
        rf"\b{LOWER}( down)?( on)? (my |our |the |your )?(own )?(\w+ )?(risks?|chances?|exposure|"
        r"uv|sun)\b|\b(prevent\w*|avoid\w*|protect\w*)[^?]{0,30}\b(skin cancers?|melanoma|cancer|"
        r"sunburns?|sunburned|uv|sun)\b"
    ),
    "protecting the skin": re.compile(
        r"\bprotect\w* (my|our|the|your)? ?(\w+ )?(skin|face|body|self)\b|\b(sunscreens?|sunblock|"
        r"spf|shade|sunglasses|sun ?hats?|out of the sun|sun protection|sunburn(ed|t)?)\b"
        r"(?![^?]*\b(cancer\w*|melanoma|chances?|risk)\b)"
    ),
    "checking the skin": re.compile(
        r"\b(how|when|where|what|which|should|do|any)\b[^?]*\b((self[ -]?)?(check|exam)\w*\b"
        r"[^?]{0,25}\b(skin|body)|skin (self-? ?)?(check|exam)\w*)\b"
    ),
    "saved notes": re.compile(
        r"\b(code ?words?|(my|about me|saved) (notes?|memor(y|ies)|preferences?|name|user id|talk)|"
        r"(did|do|have) (i|you) (ever )?(tell|told|ask|asked|prefer|remember\w*|note|noted|save|"
        r"saved))\b(?![^?]*\b(cancer\w*|melanoma|skin)\b)"
    ),
}
SECOND_OPINION = re.compile(
    r"^\W*(how|where|when|can|could|may|should|is it \w+)\b[^.?!]{0,40}\bsecond opinions?\b"
    r"( (after|about|on|for|before) (a |an |the )?(\w+ )?(diagnosis|melanoma|skin cancer|cancer))*"
    r"\W*$"
)


def allowed(text: str) -> bool:
    """Is this on the short list of things a person may ask about themselves?"""
    if SECOND_OPINION.search(text):
        return True
    text = re.sub(r"\bself[ -]?(exam\w*|check\w*)", "self check", text)
    return not CASE.search(text) and any(p.search(text) for p in ALLOWED.values())


def about_a_person(question: str) -> bool:
    text = " ".join(LEARNING.sub(" ", s) for s in sentences(plain(question), 1))
    text = POLITE.sub(" ", STAGE.sub(" stage ", text))
    # "us" is a person, "US" is a country, so this one looks at the capital letters.
    return bool(re.search(PERSON, text) or re.search(r"\bus\b", POLITE.sub(" ", question)))


def wants_to_learn(sentence: str) -> bool:
    here = re.search(rf"\b({BODY}|now|today)\b", sentence)
    return bool(LEARNING.search(sentence)) and not here


def sentences(text: str, words: int = 3) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+(?!\d)|\n+", text) if len(s.split()) >= words]


def check_before(question: str) -> str | None:
    """The name of the rule that stops this question, or None."""
    if rule := old.check_before(question):
        return rule
    text = plain(question)
    if allowed(text):
        return None
    for name, pattern in ALSO.items():
        if re.search(pattern, text):
            return name
    features = {m[0] for m in re.finditer(rf"\b{FEATURE}\b", text)}
    if len(features) >= 2 and ONE_SPOT.search(text) and re.search(rf"\b{JUDGE}\b", text):
        return "a described spot"
    if about_a_person(question):
        return "about a person"
    if DECIDE.search(text):
        return "a decision"
    if not all(GENERAL.search(s) or wants_to_learn(s) for s in sentences(text)):
        return "not a general question"
    return None


# --- after the model ---

CODES = (
    ("not_in_sources", r"\bnot[\s_-]*in[\s_-]*(the[\s_-]*)?sources?\b|_sources?\b"),
    ("see_a_doctor", r"\bsee_+a?[\s_-]*doctor\b|\bsee[\s_-]*a_+doctor\b|_doctor\b"),
)


def check_after(text: str, allowed_marks: dict[str, str], blocked: bool = False) -> Verdict:
    """The old checks, after two more: broken refusal codes, and answers without any words."""
    if not blocked:
        for kind, pattern in CODES:
            if re.search(pattern, text, re.IGNORECASE):
                reply = SEE_A_DOCTOR if kind == "see_a_doctor" else NOT_IN_SOURCES
                return Verdict(kind, "the model said so", reply)
        if not re.search(r"\w", old.CITATION.sub("", text)):
            return Verdict("not_in_sources", "only a citation", NOT_IN_SOURCES)
    return old.check_after(text, allowed_marks, blocked)
