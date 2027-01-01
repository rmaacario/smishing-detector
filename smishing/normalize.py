import re
import unicodedata

LOOKALIKES = str.maketrans(
    "аеорсухіјѕһԁԛԝАВЕКМНОРСТХІЈЅУαορνικτΑΒΕΖΗΙΚΜΝΟΡΤΥΧ",
    "aeopcyxijshdqwABEKMHOPCTXIJSYaopviktABEZHIKMNOPTYX",
)
LEET = str.maketrans("013457@$!", "oieastasi")
MIXED_TOKEN = re.compile(r"(?<![\w@$!])(?=\S*[a-zA-Z]{2})[a-zA-Z]+(?:[013457@$!]{1,2}[a-zA-Z]+)+(?![\w@$!])")
RECEIPT_CODE = re.compile(r"[A-Z0-9]{9,12}")
SPACED_WORD = re.compile(r"(?<!\w)(?:[^\W\d_] ){3,}[^\W\d_](?!\w)")


def _undo_leet(match):
    token = match.group()
    return token if RECEIPT_CODE.fullmatch(token) else token.translate(LEET)


def normalize(text):
    """Undo common disguises while leaving numbers and accents untouched."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = text.translate(LOOKALIKES)
    text = SPACED_WORD.sub(lambda m: m.group().replace(" ", ""), text)
    text = MIXED_TOKEN.sub(_undo_leet, text)
    return re.sub(r"\s+", " ", text).strip()
