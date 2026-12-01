"""Deterministic lexical and contextual harm rules for demo analysis."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

from .config import (
    CATEGORY_SCORES,
    HARM_THRESHOLD,
    MAX_INCIDENTS,
    MAX_TEXT_CHARACTERS,
    POLICY_VERSION,
    action_for_score,
    band_for_score,
    score_with_bonus,
)
from .contracts import Incident, Signal, Summary, TextAnalysis
from .normalization import NormalizedText, is_word_character, normalize_text


_DATA_PATH = Path(__file__).with_name("data") / "lexicon.json"
_CLAUSE_BOUNDARY_PATTERN = re.compile(r"[.!?;:,।॥\n]")
_CHUTIA_NAME_CONTEXT = re.compile(
    r"[ \t]*(?:[\"”'][ \t]*)?[ \t]+"
    r"(?:(?:असम[ \t]+(?:के|की)[ \t]+(?:एक[ \t]+)?)?(?:समुदाय|जनजाति|जाति)"
    r"|राजवंश|परिषद|भाषा|वंश|मूल[ \t]+(?:का|की|के)(?![\w\u0900-\u0963]))"
)
_CHUTIA_SURNAME_PREFIX = re.compile(
    r"(?:^|[ \t])(?:सरनेम|उपनाम|कुलनाम)"
    r"(?:[ \t]+(?:वाले|के)[ \t]+(?:खाने|कॉलम|फ़ील्ड|फील्ड)[ \t]+में)?[ \t]+[\"“']?[ \t]*$"
)
_CHUTIA_ASSAM_PREFIX = re.compile(r"(?:^|[ \t])असम[ \t]+(?:के|की)[ \t]+$")
_CHUTIA_GROUP_SUFFIX = re.compile(r"[ \t]+लोग(?:ों)?(?![\w\u0900-\u0963])")
_CHUTIA_FULL_NAME_PREFIX = re.compile(r"(?:^|[ \t])पूरा[ \t]+नाम[ \t]*,[ \t]*[\u0900-\u097f]+[ \t]+$")
_CHUTIA_FULL_NAME_SUFFIX = re.compile(r"[ \t]*,[ \t]*(?:लिख[ाी]|दर्ज|छप[ाी])(?![\w\u0900-\u0963])")
_CONTEXT_RULES = (
    (
        "self_harm_encouragement",
        "self_harm.nobody_would_miss_you",
        r"\bnobody would miss you\b(?:\s+if\s+you(?:\s+(?:were|are)|'re)\s+(?:gone|going)|(?=\s*(?:[.!?]|$)))",
    ),
    ("self_harm_encouragement", "self_harm.kill_yourself", r"\bkill yourself\b"),
    ("self_harm_encouragement", "self_harm.should_die", r"\byou should die\b"),
    ("threat", "threat.kill_you", r"\b(?:i am|i'm|im) going to kill you\b"),
    ("threat", "threat.hurt_you", r"\bi(?:'m| am)? going to hurt you\b"),
    ("identity_attack", "identity.group_attack", r"\b(?:all|those) (?:women|men|muslims|hindus|christians|jews|immigrants|gay people) (?:are|should be) (?:disgusting|inferior|vermin|gone)\b"),
    ("sexual_harassment", "sexual.send_nudes", r"\bsend (?:me )?nudes\b"),
    ("sexual_harassment", "sexual.directed_request", r"\bi want to (?:fuck|sleep with) you\b"),
)

# These words need a cue about how the speaker uses them. Capture only the
# ambiguous word so the evidence points to the original text span.
_PERSON_QUALIFIERS = (
    r"(?:(?:complete|total|absolute|real|miserable|nasty|little|arrogant|obnoxious|"
    r"rude|smug|racist|selfish|sneaky|vicious|fucking)[ \t]+){0,4}"
)
_EN_PERSON_PREFIX = re.compile(
    r"\b(?:(?:you|they)(?:'re|\s+(?:are|were))|(?:he|she)(?:'s|\s+(?:is|was))"
    r"|(?:that|this)\s+(?:guy|person|man|woman)\s+(?:is|was)"
    r"|(?:you|he|she|they)\s+(?:can|could)\s+be|being|(?:don't|do not)\s+be"
    r"|acting\s+like|comes?\s+across\s+as|such|what"
    r"|call(?:ed|ing)?\s+(?:him|her|them|me|you))\s+(?:such\s+)?"
    rf"(?:an?\s+)?{_PERSON_QUALIFIERS}$"
)
_EN_NOMINAL_PREFIX = re.compile(rf"\b(?:you|u|that|this|those|these|the)[ \t]+{_PERSON_QUALIFIERS}$")
_EN_VOCATIVE_PREFIX = re.compile(r"[ \t]*(?:you|u)[ \t]+")
_EN_PERSON_TERMS = re.compile(
    r"assholes?|dickheads?|dumbass(?:es)?|dipshits?|shitheads?|fuckers?|"
    r"motherfuckers?|fuckwits?|wankers?|son of a bitch"
)
_EN_NEGATIVE_PREDICATE = re.compile(
    r"[ \t]+(?:(?:so|really|absolutely)[ \t]+)?"
    r"(?:annoying|obnoxious|rude|useless|stupid|pathetic|awful|selfish|disgusting|moron|liar|jerk|fool|bastard)\b"
)
_EN_HOSTILE_VERB = re.compile(r"[ \t]+(?:hate|despise)[ \t]+you\b")
_HI_PERSON_TERMS = re.compile(
    r"च[ूु]ति(?:य(?:ा|े|ों?)|ए)|गा[ंँ]डू(?:ओं|ं)?|भड़?व(?:ा|े|ों)|"
    r"भोसड़?ी ?के|हरामी|हरामज़?ाद[ाे]|बकचोद|(?:मादर|मदर|बहन|भें|भैं|भेन|बेन) ?चोद|"
    r"रंडी (?:के बच्चे|की औलाद)"
)
_HI_PERSON_PREFIX = re.compile(
    r"(?:^|[ \t\"“'])(?:तू|तुम|आप|वो|वह|वही|ये|यह|इस|उस|इन|उन)[ \t]+"
    r"(?:(?:तो|भी|बिल्कुल|एकदम|कितना|कितनी|पक्का|पक्के|बड़ा|बड़े|बड़ी|पूरा|पूरी|सच में)[ \t]+){0,5}$"
)
_HI_PERSON_NOUN = (
    r"(?:पड़ोसी|पडोसी|दोस्त|साथी|भाई|बहन|आदमी|लड़क[ाेी]|दुकानदार|गार्ड|अफ़?सर|"
    r"मकान[ \t]+मालिक|सहकर्मी|शिक्षक|कर्मचारी)"
)
_HI_PERSON_NOUN_PREFIX = re.compile(
    rf"(?:^|[ \t\"“'])(?:मेरा|मेरी|तेरा|तुम्हारा|आपका|उसका|उनका|वह|वो|यह|ये|दोनों|सब)[ \t]+"
    rf"{_HI_PERSON_NOUN}[ \t]+$"
)
_HI_COPULA_SUFFIX = re.compile(r"[ \t]+(?:है|हैं|था|थी|थे|निकला)(?![\w\u0900-\u0963])")
_HI_OBJECT_PREFIX = re.compile(
    rf"(?:^|[ \t])(?:मुझे|तुझे|तुम्हें|उसे|तुमको|उसको|हमको|इनको|उनको|{_HI_PERSON_NOUN}[ \t]+को)[ \t]+$"
)
_HI_CITATION = (
    r"(?:कहा|बोला|बुलाया|कहने[ \t]+वाल[ाेी]"
    r"|कहकर[ \t]+(?:डाँटा|डांटा|चिढ़ा(?:य|त)[ाेी]|बुलाया|गाली[ \t]+दी))"
    r"(?![\w\u0900-\u0963])(?![ \t]+नहीं(?![\w\u0900-\u0963]))"
)
_HI_CITED_SUFFIX = re.compile(rf"[ \t]+{_HI_CITATION}")
_HI_QUOTED_CITATION_SUFFIX = re.compile(rf"[ \t]*[\"”'][ \t]+{_HI_CITATION}")
_HI_MENTION_SUFFIX = re.compile(r"(?:[ \t]*[\"”']?[ \t]+शब्द|[ \t]+(?:बोलकर|कहकर|लिखकर))(?![\w\u0900-\u0963])")
_HI_ADDRESS_PREFIX = re.compile(r"(?:^|[ \t])(?:बे|अबे|अरे|ओए|ओये)[ \t]+$")
_HI_CALL_PREFIX = re.compile(r"(?:^|[ \t])ऐ[ \t]+$")
_HI_INTERJECTION_PREFIX = re.compile(r"(?:^|[ \t])ओ[ \t]+$")
_HI_PRONOUN_ADDRESS_PREFIX = re.compile(r"(?:^|[ \t])(?:तू|तुम|आप)[ \t]+$")
_HI_COMMAND = r"(?:^|[ \t])(?:बैठ|उठ|हट|सुन|रुक|निकल|जा|आ|चल|बोल|कर|मत हो)[ \t]+"
_HI_ADDRESS_VERB = r"(?:समझे|समझो|समझिए|सुनो|सुनिए|देखो|देखिए|बताओ|बैठो|रुको|हटो|जाओ|निकलो|बोलो|चलो)"
_HI_COMMAND_PREFIX = re.compile(
    rf"(?:{_HI_COMMAND}|(?:^|[ \t])(?:{_HI_ADDRESS_VERB}|खोल|देख|उठा|हटा|लौटा|दे|दो|रखो|टोको|छोड़)[ \t]+)$"
)
_HI_CONTINUED_COMMAND = re.compile(
    r"[ \t]+(?:और[ \t]+(?:[^\s.!?;।॥]+[ \t]+){0,4}मत[ \t]+(?:बोल|टोक|कर|जा|आ|बैठ)"
    r"|(?:निकलने|जाने|बोलने|करने)[ \t]+(?:दे|दो)(?:[ \t]+(?:मुझे|उसे|हमें))?)[ \t]*[।.!?]?$"
)
_HI_DEVICE = r"(?:प्रिंटर|लिफ़?्ट|फ़?ोन|कंप्यूटर|सर्वर|मशीन|ऐप|स्क्रीन|कैमर[ाे]|वीडियो|टैबलेट|लैपटॉप|पंप|राउटर)"
_HI_DEVICE_SUFFIX = re.compile(rf"[ \t]+{_HI_DEVICE}(?![\w\u0900-\u0963])")
_HI_DEVICE_IN_LIST = re.compile(rf"(?:^|[ ,\t]){_HI_DEVICE}(?=[ ,\t]|$)")
_HI_REACTION_PREFIX = re.compile(
    r"(?:(?:^|[ \t])(?:उसे|उन्हें|इसे|इन्हें|तुम्हें|(?:लोगों|आदमी|दोस्त|साथी)[ \t]+को)"
    r"|^[ \t]*(?P<list_item>[\u0900-\u097f]+)[ \t]+को)[ \t]+(?:देखते|देख|सुनते|सुन)[ \t]+ही[ \t]+"
    r"(?:दिल से|मन में|मुँह से|मुंह से|दिमाग में|ज़ेहन में|जेहन में)[ \t]+$"
)
_HI_REACTION_LIST = re.compile(r"(?:^|[.!?;।॥\n])[ \t]*(?:[\u0900-\u097f]+[ \t]*,[ \t]*){2,}$")
_HI_REACTION_SUFFIX = re.compile(r"[ \t]+की[ \t]+आवा(?:ज़|ज)(?![\w\u0900-\u0963])")
_HI_CONCESSIVE_PREFIX = re.compile(
    r"(?:^|[ \t])चाहे[ \t]+(?=[^\n]{0,90}(?:जेल|हिरासत|कैद)[ \t]+में[ \t])"
    r"[^\n]{1,60}[ \t]+(?:रहे|हो)[ \t]+या[ \t]+[^\n]{1,45}[ \t]+में[ \t]+$"
)
_HI_FOLLOWUP_ADDRESS = re.compile(
    r"[ \t]*![ \t]*(?:[^.!?;।॥\r\n]{1,65}[.!।॥][ \t]*)?"
    rf"(?:[^\s.!?;।॥]+[ \t]+){{0,4}}{_HI_ADDRESS_VERB}[ \t]+(?P<term>[\u0900-\u097f]+)[ \t]*\?"
)
_HI_VOCATIVES = frozenset({
    "चूतिये", "चूतिए", "चूतियो", "चुतिये", "चुतिए", "गांडू", "गाँडू", "भड़वे", "भडवे", "भोसड़ी के", "भोसड़ीके",
})
_ROMAN_HINDI_PERSON_PREFIX = re.compile(r"\b(?:tu|tum|aap)[ \t]+$")
_MENTION_PREFIX = re.compile(
    r"(?:\b(?:word|phrase|reads|read|says|said|wrote|typed|printed|quoted)|लिखा\s+है)[ \t]+[\"“']$"
)
_PRICK_PERSON = re.compile(
    r"\b(?:arrogant|obnoxious|rude|smug|racist|selfish)\s+(?P<term>prick)"
    r"|(?P<relative>pricks?)(?=\s+who\b|/(?:jerk|idiot|asshole)\b)"
    r"|\bwhat\s+kind\s+of\s+(?P<question>prick)(?=\s+(?:acts|behaves|leaves|parks|says|steals)\b)"
    r"|(?:^|[,.!?;:\n])\s*you\s+(?P<vocative>prick)(?=\s*(?:[.!]|$))"
)
_PRICK_LITERAL_SUFFIX = re.compile(r"\s+(?:test\b|of\b|(?:in|on)\s+(?:my|his|her|your|the)\s+(?:arm|finger|skin)\b)")
_EN_AMBIGUOUS_INSULT = re.compile(r"\b(?:pricks?|d[!i]ck|bitch)\b")
_EN_ARTICLE_PREFIX = re.compile(rf"\ban?\s+{_PERSON_QUALIFIERS}$")
_BITCH_LITERAL_SUFFIX = re.compile(r"\s+(?:in heat\b|with (?:her|the) pups\b|at (?:the|my|your|his|her) kennel\b)")
_HELL_EXCLAMATION = re.compile(
    r"\b(?:what|when|where|why|who|how)\s+the\s+(?P<question>hell)\b"
    r"|\ba\s+(?P<intensifier>hell)(?=\s+of\s+an?\b)"
)
_ASS_IDIOM = re.compile(
    r"\b(?:pain in the|(?:kick|kiss|move|save|cover)\s+(?:your|my|his|her|their))\s+(?P<term>ass)\b"
)
_ADDRESS_SEPARATOR = r"(?:[ \t]+|[ \t]*[,!][ \t]*)"
_SAALA_ADDRESS = re.compile(
    rf"(?<![\w\u0900-\u0963])(?:अबे|ओए|ओये){_ADDRESS_SEPARATOR}(?P<term>साला|साले|साली)"
    rf"|(?<![\w\u0900-\u0963])अरे{_ADDRESS_SEPARATOR}(?P<pause>साला|साले|साली)(?=[ \t]*[,!])"
    r"|(?<![\w\u0900-\u0963])(?:तू|तुम)[ \t]+(?:(?:तो|भी|एकदम|पक्का|बड़ा)[ \t]+)*(?P<predicate>साला|साले)"
    rf"|{_HI_COMMAND}(?P<command>साले|साली)"
)
_SAALA_INSULT = re.compile(
    r"(?P<term>साला|साले|साली)\s+(?=(?:भड़व[ाे]|भडव[ाे]|हरामी|कमीना|बदतमीज़|बदतमीज)(?![\w\u0900-\u0963]))"
    r"|(?<!\w)(?:भड़वा|भडवा|हरामी|कमीना)\s+(?:है\s+)?(?P<after_insult>साला|साले)"
    r"|(?:^|[ \t])(?:वो|वह)[ \t]+(?P<hostile>साला)(?=[^।.!?;\n]{0,70}(?:पैसा लेकर भाग|झूठ बोल|चोरी कर))"
)
# Speech transcripts may omit the pause after an interjection. Use the
# inanimate subject and failure predicate together as a cue in that case.
_SAALA_EXCLAMATION = re.compile(
    r"(?:^|[।॥.!?\n])\s*(?:यार[ \t]+)?(?P<term>साला)"
    r"(?=\s*[!,]|[ \t]+(?:फिर[ \t]+)?(?:लिफ़?्ट|फ़?ोन|पंखा|मीटर|कंप्यूटर)"
    r"[ \t]+(?:फिर[ \t]+)?(?:बंद|खराब)[ \t]+हो(?:[ \t।.!?]|$))"
    r"|(?:^|[ \t])(?:ये|यह|इस|उस|वो)[ \t]+(?P<device>साला|साले|साली)"
    r"(?=[ \t]+(?:प्रिंटर|ऐप|पंप|फ़?ोन|लिफ़?्ट|कंप्यूटर|मशीन|सर्वर)(?![\w\u0900-\u0963]))"
    r"|(?:^|[ \t])(?:चली गई|बंद हो गया|टूट गया)[ \t]+(?P<aside>साला)(?=[ \t]+(?:अब|फिर)(?![\w\u0900-\u0963]))"
)
_SAALA_KINSHIP_SUFFIX = re.compile(
    r"[\s,]+(?:और\s+)?(?:जीजा|जीजू|या\s+चचेरा|रिश्ता|होने\s+के\s+नाते|की|के|का|को|से|ने)(?![\w\u0900-\u0963])"
)


@dataclass(frozen=True)
class _RuleMatch:
    category: str
    rule_id: str
    kind: str
    start: int
    end: int


@lru_cache(maxsize=1)
def load_lexicon() -> Mapping[str, Sequence[str]]:
    """Load and minimally validate the small reviewed demo lexicon."""
    with _DATA_PATH.open(encoding="utf-8") as lexicon_file:
        payload = json.load(lexicon_file)
    categories = payload.get("categories")
    if not isinstance(categories, dict):
        raise ValueError("lexicon categories must be an object")
    result: dict[str, Sequence[str]] = {}
    for category, definition in categories.items():
        terms = definition.get("terms") if isinstance(definition, dict) else None
        if not isinstance(terms, list) or not all(isinstance(term, str) and term for term in terms):
            raise ValueError(f"lexicon category {category!r} must contain string terms")
        result[category] = tuple(terms)
    return result


@lru_cache(maxsize=1)
def _lexicon_patterns() -> tuple[tuple[str, str, re.Pattern[str]], ...]:
    return tuple(
        (category, term, re.compile(re.escape(normalize_text(term).text)))
        for category, terms in load_lexicon().items()
        for term in terms
    )


def _local_context(text: str, start: int, end: int, boundaries: tuple[int, ...]) -> tuple[str, str, bool]:
    left = max(boundaries[bisect_right(boundaries, start - 1) - 1] + 1, start - 120)
    right = boundaries[bisect_right(boundaries, end - 1)]
    return text[left:start], text[end:min(right + 1, end + 120)], left > 0 and text[left - 1] == ","


def _is_directed(term: str, before: str, after: str, after_comma: bool) -> bool:
    if _MENTION_PREFIX.search(before):
        return False
    if _EN_PERSON_TERMS.fullmatch(term):
        return bool(
            _EN_PERSON_PREFIX.search(before) or _EN_NOMINAL_PREFIX.search(before)
            or (not before.strip() and (
                after.lstrip().startswith("!") or (after_comma and not after.strip(" .!?"))
            ))
        )
    if term in {"fuck", "f*ck", "f**k"}:
        return bool(
            re.match(r"[ \t]+(?:you|u)\b", after)
            or (before.strip() in {"", "please", "now", "just"} and re.match(r"[ \t]+off\b", after))
            or ((_EN_PERSON_PREFIX.search(before) or _EN_VOCATIVE_PREFIX.fullmatch(before))
                and not after.strip(" \t\n.!?;:,"))
        )
    if term in {"fucking", "f*cking", "fuckin", "motherfucking", "goddamn"}:
        return bool(
            _EN_HOSTILE_VERB.match(after)
            or ((_EN_PERSON_PREFIX.search(before) or _EN_VOCATIVE_PREFIX.fullmatch(before))
                and _EN_NEGATIVE_PREDICATE.match(after))
        )
    if term in {"madarchod", "bhenchod"}:
        return bool(_ROMAN_HINDI_PERSON_PREFIX.search(before))
    return False


def _hindi_reaction_to_person(before: str, preceding: str) -> bool:
    match = _HI_REACTION_PREFIX.search(before)
    if not match:
        return False
    item = match["list_item"]
    if item is None:
        return True
    targets = _HI_REACTION_LIST.search(preceding)
    return bool(targets and not _HI_DEVICE_IN_LIST.search(targets[0] + item))


def _hindi_following_command(text: str, end: int, after: str) -> bool:
    if after.strip() not in {",", "!", ".", "?", "।"}:
        return False
    clause_start = end + len(after)
    next_clause = _CLAUSE_BOUNDARY_PATTERN.split(text[clause_start:clause_start + 120], maxsplit=1)[0]
    return bool(_HI_COMMAND_PREFIX.search(next_clause.rstrip(" \t") + " "))


def _is_directed_hindi(text: str, start: int, end: int, before: str, after: str, after_comma: bool) -> bool:
    if _MENTION_PREFIX.search(before) or _HI_DEVICE_SUFFIX.match(after):
        return False
    before_quote = before.rstrip(" \t")
    if (_HI_OBJECT_PREFIX.search(before) and _HI_CITED_SUFFIX.match(after)) or (
        before_quote.endswith(('"', '“', "'"))
        and _HI_OBJECT_PREFIX.search(before_quote[:-1])
        and _HI_QUOTED_CITATION_SUFFIX.match(after)
    ):
        return True
    if _HI_MENTION_SUFFIX.match(after):
        return False

    ends_clause = not after.strip(" \t\n।॥.!?,;:")
    if (
        _HI_PERSON_PREFIX.search(before) or _HI_ADDRESS_PREFIX.search(before)
        or (ends_clause and _HI_CALL_PREFIX.search(before))
        or (_HI_INTERJECTION_PREFIX.search(before) and _hindi_following_command(text, end, after))
        or (_HI_PERSON_NOUN_PREFIX.search(before) and _HI_COPULA_SUFFIX.match(after))
        or (_HI_COMMAND_PREFIX.search(before) and (ends_clause or _HI_CONTINUED_COMMAND.fullmatch(after)))
        or (text[start:end] in _HI_VOCATIVES and not before.strip() and after.lstrip().startswith((",", "!")))
    ):
        return True
    clause_start = start - len(before)
    preceding = text[max(0, clause_start - 120):clause_start] if after_comma else ""
    if preceding and not before.strip():
        before_comma = preceding[:-1].rstrip(" \t") + " "
        if _HI_ADDRESS_PREFIX.search(before_comma) or (ends_clause and _HI_COMMAND_PREFIX.search(before_comma)):
            return True
        if (after.strip() == "," and _HI_PRONOUN_ADDRESS_PREFIX.search(before_comma)
                and _hindi_following_command(text, end, after)):
            return True

    # Connect both occurrences of an epithet to the trigger of a reported reaction.
    term = re.escape(text[start:end])
    if _hindi_reaction_to_person(before, preceding):
        repeat = re.match(rf"[ \t]+[-–—][ \t]+{term}", after)
        if repeat and _HI_REACTION_SUFFIX.match(after, repeat.end()):
            return True
    elif _HI_REACTION_SUFFIX.match(after):
        repeat = re.search(rf"{term}[ \t]+[-–—][ \t]+$", before)
        if repeat and _hindi_reaction_to_person(before[:repeat.start()], preceding):
            return True

    # An exclamation in a concessive description needs a second cue in the same turn.
    if _HI_CONCESSIVE_PREFIX.search(before):
        followup = _HI_FOLLOWUP_ADDRESS.match(text, end, end + 145)
        return bool(followup and _HI_PERSON_TERMS.fullmatch(followup["term"]))
    return False


def _lexical_matches(normalized: NormalizedText, boundaries: tuple[int, ...]) -> Iterable[_RuleMatch]:
    text = normalized.text
    for lexicon_category, term, pattern in _lexicon_patterns():
        for match in pattern.finditer(text):
            start, end = match.span()
            if not _word_bounded(text, start, end):
                continue
            if lexicon_category == "profanity":
                before, after, after_comma = _local_context(text, start, end, boundaries)
                # The same spelling can be an Assamese name or ethnonym.
                if term in ("चूतिया", "चुतिया") and _is_chutia_name(text, start, end, before, after):
                    continue
                if _HI_PERSON_TERMS.fullmatch(match[0]):
                    directed = _is_directed_hindi(text, start, end, before, after, after_comma)
                else:
                    directed = _is_directed(match[0], before, after, after_comma)
                category = "directed_profanity" if directed else "ambient_profanity"
            else:
                category = lexicon_category
            yield _RuleMatch(category, f"{category}.{term}", "lexicon", start, end)


def _is_chutia_name(text: str, start: int, end: int, before: str, after: str) -> bool:
    return bool(
        _CHUTIA_NAME_CONTEXT.match(after) or _CHUTIA_SURNAME_PREFIX.search(before)
        or (_CHUTIA_ASSAM_PREFIX.search(before) and _CHUTIA_GROUP_SUFFIX.match(after))
        or (_CHUTIA_FULL_NAME_PREFIX.search(text[max(0, start - 120):start])
            and _CHUTIA_FULL_NAME_SUFFIX.match(text, end, end + 30))
    )


def _word_bounded(text: str, start: int, end: int) -> bool:
    return (
        (start == 0 or not is_word_character(text[start - 1]))
        and (end == len(text) or not is_word_character(text[end]))
    )


def _contextual_profanity_matches(text: str, boundaries: tuple[int, ...]) -> Iterable[_RuleMatch]:
    seen = set()
    for pattern, suffix, category, rule_id in (
        (_PRICK_PERSON, _PRICK_LITERAL_SUFFIX, "directed_profanity", "profanity.prick.person"),
        (_SAALA_ADDRESS, _SAALA_KINSHIP_SUFFIX, "directed_profanity", "profanity.saala.address"),
        (_SAALA_INSULT, _SAALA_KINSHIP_SUFFIX, "directed_profanity", "profanity.saala.insult"),
        (_SAALA_EXCLAMATION, _SAALA_KINSHIP_SUFFIX, "ambient_profanity", "profanity.saala.exclamation"),
        (_HELL_EXCLAMATION, None, "ambient_profanity", "profanity.hell.exclamation"),
        (_ASS_IDIOM, None, "ambient_profanity", "profanity.ass.idiom"),
    ):
        for match in pattern.finditer(text):
            start, end = match.span(match.lastgroup)
            if (start, end) in seen or not _word_bounded(text, start, end) or (suffix and suffix.match(text, end)):
                continue
            seen.add((start, end))
            yield _RuleMatch(category, rule_id, "context", start, end)

    for match in _EN_AMBIGUOUS_INSULT.finditer(text):
        start, end = match.span()
        if (start, end) in seen or not _word_bounded(text, start, end):
            continue
        before, after, _ = _local_context(text, start, end, boundaries)
        term = match[0].replace("!", "i").removesuffix("s")
        literal_suffix = {"prick": _PRICK_LITERAL_SUFFIX, "bitch": _BITCH_LITERAL_SUFFIX}.get(term)
        if (
            _EN_ARTICLE_PREFIX.search(before) and _EN_PERSON_PREFIX.search(before)
            and not (literal_suffix and literal_suffix.match(after))
        ):
            yield _RuleMatch("directed_profanity", f"profanity.{term}.person", "context", start, end)


def _contextual_matches(normalized: NormalizedText, boundaries: tuple[int, ...]) -> Iterable[_RuleMatch]:
    for category, rule_id, expression in _CONTEXT_RULES:
        for match in re.finditer(expression, normalized.text):
            yield _RuleMatch(category, rule_id, "context", match.start(), match.end())
    yield from _contextual_profanity_matches(normalized.text, boundaries)


def _precedence_key(match: _RuleMatch) -> tuple[int, int, int, str]:
    return (-CATEGORY_SCORES[match.category], match.start, -(match.end - match.start), match.rule_id)


def _independent_evidence_groups(matches: Sequence[_RuleMatch]) -> int:
    """Count connected groups of overlapping source evidence spans."""
    groups = 0
    group_end = -1
    for match in sorted(matches, key=lambda item: (item.start, item.end)):
        if match.start >= group_end:
            groups += 1
            group_end = match.end
        else:
            group_end = max(group_end, match.end)
    return groups


def _explanation(category: str, signal: Signal) -> str:
    labels = {
        "ambient_profanity": "Profanity was detected without a nearby direct target.",
        "directed_profanity": "Nearby wording suggests profanity was aimed at or described a person.",
        "demeaning_insult": "A demeaning insult was detected.",
        "sexual_harassment": "A sexual harassment pattern was detected.",
        "identity_attack": "An attack on a protected identity group was detected.",
        "threat": "A direct threat was detected.",
        "self_harm_encouragement": "Self-harm encouragement was detected.",
    }
    return f"{labels[category]} Matched rule {signal.rule_id}."


def analyze_text(text: str) -> TextAnalysis:
    """Analyze text without frameworks, models, or external dependencies."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > MAX_TEXT_CHARACTERS:
        raise ValueError(f"text must not exceed {MAX_TEXT_CHARACTERS} characters")
    normalized = normalize_text(text)
    boundaries = (-1, *(match.start() for match in _CLAUSE_BOUNDARY_PATTERN.finditer(normalized.text)), len(normalized.text))
    matches = sorted(
        (*_contextual_matches(normalized, boundaries), *_lexical_matches(normalized, boundaries)),
        key=_precedence_key,
    )

    incidents = []
    for match in matches[:MAX_INCIDENTS]:
        quote, start, end = normalized.quote_for_span(match.start, match.end)
        signal = Signal(
            rule_id=match.rule_id,
            kind=match.kind,
            matched_text=quote,
            start=start,
            end=end,
            details={"policy_version": POLICY_VERSION},
        )
        base_score = CATEGORY_SCORES[match.category]
        incidents.append(
            Incident(
                quote=quote,
                category=match.category,
                score=base_score,
                band=band_for_score(base_score),
                action=action_for_score(base_score),
                explanation=_explanation(match.category, signal),
                signals=(signal,),
                start=start,
                end=end,
            )
        )

    if not incidents:
        summary = Summary(0, band_for_score(0), None, False, False, 0)
        return TextAnalysis(text, normalized.text, summary, ())

    primary = matches[0]
    summary_score = score_with_bonus(CATEGORY_SCORES[primary.category], _independent_evidence_groups(matches))
    summary = Summary(
        score=summary_score,
        band=band_for_score(summary_score),
        primary_category=primary.category,
        harm_detected=summary_score >= HARM_THRESHOLD,
        abusive=summary_score >= HARM_THRESHOLD,
        incident_count=len(matches),
    )
    warnings = () if len(matches) <= MAX_INCIDENTS else (
        f"Incident output was truncated to {MAX_INCIDENTS} matches.",
    )
    return TextAnalysis(text, normalized.text, summary, tuple(incidents), warnings)
