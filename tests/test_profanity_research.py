import json
from pathlib import Path

import pytest

from backend.rules import analyze_text


DATA = Path(__file__).resolve().parents[1] / "backend/data/profanity_research/development.jsonl"
CASES = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
PROFANITY = {"ambient_profanity", "directed_profanity"}


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_profanity_span_and_direction(case):
    text = case["text"]
    incidents = [incident for incident in analyze_text(text).incidents if incident.category in PROFANITY]
    actual = sorted((i.start, i.end, i.category, i.quote) for i in incidents)
    expected = [
        (span["start"], span["end"], span["category"], text[span["start"]:span["end"]])
        for span in case["spans"]
    ]
    assert actual == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("You fuck!", "directed_profanity"),
    ("You fucking bastard.", "directed_profanity"),
    ("You fuck with the inputs until it works.", "ambient_profanity"),
])
def test_distinguishes_vocatives_from_vulgar_verbs(text, expected):
    analysis = analyze_text(text)
    assert [incident.category for incident in analysis.incidents] == [expected]


DIRECTED = "directed_profanity"
AMBIENT = "ambient_profanity"


@pytest.mark.parametrize(("text", "spans"), [
    ("अब वापस जा बे चुतिये", [("चुतिये", DIRECTED)]),
    ("अब बात समझे भड़वा?", [("भड़वा", DIRECTED)]),
    ("चाहे घर में रहे या हिरासत में मादरचोद! मैंने साफ कहा। समझे भड़वा?",
     [("मादरचोद", DIRECTED), ("भड़वा", DIRECTED)]),
    ("उसे देखते ही मन में भड़वा - भड़वा की आवाज़ गूँजती है।",
     [("भड़वा", DIRECTED), ("भड़वा", DIRECTED)]),
    ("मैंने रिकॉर्डिंग में भड़वा - भड़वा की आवाज़ सुनी।",
     [("भड़वा", AMBIENT), ("भड़वा", AMBIENT)]),
    ("बैग चाहे कार में रहे या दफ़्तर में मादरचोद! समझे हरामी?",
     [("मादरचोद", AMBIENT), ("हरामी", DIRECTED)]),
    ("चाहे घर में रहे या हिरासत में मादरचोद!\nसमझे हरामी?",
     [("मादरचोद", AMBIENT), ("हरामी", DIRECTED)]),
    ("बे, मेरा साला आ रहा है।", []),
    ("समझे चूतिया समुदाय का इतिहास अलग है।", []),
    ("अपनी चप्पल उठा, गांडू।", [("गांडू", DIRECTED)]),
    ("ठीक से सुनो, मादरचोद, मैंने क्या कहा था।", [("मादरचोद", DIRECTED)]),
    ("बैग खोल भड़वे", [("भड़वे", DIRECTED)]),
    ("उसने कहा, “वह गांडू फिर देर से आया।”", [("गांडू", DIRECTED)]),
    ("उसने कहा, “मेरा दोस्त हरामी है।”", [("हरामी", DIRECTED)]),
    ("उन्होंने मुझे ‘भोसड़ी के’ कहकर चिढ़ाया।", [("भोसड़ी के", DIRECTED)]),
    ("मैंने उसे ‘भोसड़ी के’ शब्द का मतलब बताया।", [("भोसड़ी के", AMBIENT)]),
    ("सुनो, चूतिया समुदाय की यह परंपरा पुरानी है।", []),
    ("उसने बताया, “यह चूतिया भाषा का पुराना नाम है।”", []),
    ("उसने कहा, “वह चूतिया मूल का है।”", []),
    ("उपनाम के कॉलम में ‘चुतिया’ लिखा है।", []),
    ("असम के चुतिया लोगों की परंपराओं पर लेख है।", []),
    ("“चूतिया” असम के एक समुदाय का नाम है।", []),
    ("निमंत्रण में उनका पूरा नाम, सुनीता चुतिया, छपा है।", []),
    ("यह चूतिया प्रिंटर फिर अटक गया।", [("चूतिया", AMBIENT)]),
    ("वीडियो को देखते ही मुँह से मादरचोद - मादरचोद की आवाज़ निकलती है।",
     [("मादरचोद", AMBIENT), ("मादरचोद", AMBIENT)]),
    ("फोन, स्क्रीन, और कैमरे को देखते ही मुँह से हरामी - हरामी की आवाज़ निकली।",
     [("हरामी", AMBIENT), ("हरामी", AMBIENT)]),
    ("ओ हरामी! रास्ता छोड़।", [("हरामी", DIRECTED)]),
    ("ऐ चुतिए, पहले अपनी बारी का इंतज़ार कर।", [("चुतिए", DIRECTED)]),
    ("तुम लोग यहाँ से हटो, चूतियो!", [("चूतियो", DIRECTED)]),
    ("मेरी पूरी बात सुन बहनचोद और बीच में मत टोक।", [("बहनचोद", DIRECTED)]),
    ("बक्सा उठा हरामी जाने दे मुझे।", [("हरामी", DIRECTED)]),
    ("और तुम, बहनचोद, ये बैग नीचे रखो।", [("बहनचोद", DIRECTED)]),
    ("उसने मेरे पड़ोसी को चूतिया कहा।", [("चूतिया", DIRECTED)]),
    ("वह उस साथी को ‘हरामी’ कहकर चिढ़ाता था।", [("हरामी", DIRECTED)]),
    ("मेरी बहन को गांडू कहने वाला आदमी वापस आया।", [("गांडू", DIRECTED)]),
    ("वह बोली, “उसका मकान मालिक चूतिया है।”", [("चूतिया", DIRECTED)]),
    ("दोनों गार्ड गाँडू हैं और उनका अफसर बहनचोद है।", [("गाँडू", DIRECTED), ("बहनचोद", DIRECTED)]),
    ("अरे, ‘चुतिए’ शब्द की वर्तनी देखो।", [("चुतिए", AMBIENT)]),
    ("ओ मादरचोद! गैस फिर खत्म हो गई।", [("मादरचोद", AMBIENT)]),
    ("मैंने कर्मचारी को हरामी कहकर नहीं पुकारा।", [("हरामी", AMBIENT)]),
    ("उस आदमी को ‘चूतिया’ कहने से मना किया गया।", [("चूतिया", AMBIENT)]),
    ("उसके दोस्त को ‘हरामी’ शब्द की वर्तनी बताओ।", [("हरामी", AMBIENT)]),
    ("ज़रा सुन मादरचोद प्रिंटर फिर से अटक गया।", [("मादरचोद", AMBIENT)]),
    ("ऐ, अपने साले को बुलाओ।", []),
])
def test_hindi_target_cues_preserve_exact_profanity_spans(text, spans):
    incidents = sorted(analyze_text(text).incidents, key=lambda item: item.start)
    expected = []
    cursor = 0
    for quote, expected_category in spans:
        start = text.index(quote, cursor)
        cursor = start + len(quote)
        expected.append((start, cursor, quote, expected_category))
    assert [(i.start, i.end, i.quote, i.category) for i in incidents] == expected
