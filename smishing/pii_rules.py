import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.)[^\s]+", re.I)
CPF = re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
MZ_PHONE = re.compile(r"(?<!\d)(?:\+?258[ .-]?)?8[2-7](?:[ .-]?\d){7}(?!\d)")
INTL_PHONE = re.compile(r"(?<![\w+])\+\d(?:[ .-]?\d){8,13}(?!\d)")
BR_PHONE = re.compile(r"(?<!\d)\(?\d{2}\)?[ .-]?9\d{4}[ .-]?\d{4}(?!\d)")
LONG_NUMBER = re.compile(r"(?<![\d.,])\d{7,}(?![\d.,]*\d)")
CODE = re.compile(r"(?i)(\b(?:c[oó]digo|pin|otp|senha|token)\b[^\d\n]{0,45})(\d{4,8})(?!\d)")
NAME = re.compile(
    r"(?i:(\b(?:em nome|no nome|nome|titular)\s*(?:(?:(?:de|da|do|d|é|e|vem|sai|esta|está)\b|[:.,(])\s*)*))"
    r"((?!(?i:de|da|do|mpesa|m-pesa|conta)\b)[^\W\d_]{2,}(?:\s+(?!(?i:ok|oky|mpesa|m-pesa|ponto)\b)[^\W\d_]+){0,4})"
)
COUNTERPARTY = re.compile(r"(<TELEFONE> - )([^\W\d_]+(?: [^\W\d_]+){0,4})(?= aos\b)")


def _valid_cpf(number):
    d = [int(c) for c in re.sub(r"\D", "", number)]
    if len(set(d)) == 1:
        return False
    return all(
        sum(x * w for x, w in zip(d, range(n + 1, 1, -1))) * 10 % 11 % 10 == d[n] for n in (9, 10)
    )


def _valid_card(number):
    d = [int(c) for c in re.sub(r"\D", "", number)][::-1]
    return sum(x if i % 2 == 0 else sum(divmod(2 * x, 10)) for i, x in enumerate(d)) % 10 == 0


def _mask_url(match):
    host = re.sub(r"(?i)^https?://", "", match.group())
    host = re.split(r"[/?#]", host)[0].split("@")[-1]
    return f"<LINK:{host.lower()}>"


def mask(text):
    """Replace personal data with typed markers. Amounts and link domains are kept."""
    text = URL.sub(_mask_url, text)
    text = EMAIL.sub("<EMAIL>", text)
    text = CARD.sub(lambda m: "<CARTAO>" if _valid_card(m.group()) else m.group(), text)
    text = CPF.sub(lambda m: "<CPF>" if _valid_cpf(m.group()) else m.group(), text)
    for pattern in (INTL_PHONE, MZ_PHONE, BR_PHONE):
        text = pattern.sub("<TELEFONE>", text)
    text = CODE.sub(r"\1<CODIGO>", text)
    text = LONG_NUMBER.sub("<CONTA>", text)
    text = NAME.sub(r"\1<NOME>", text)
    return COUNTERPARTY.sub(r"\1<NOME>", text)
