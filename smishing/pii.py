"""Personal data masking with Presidio, a Portuguese spaCy model and local recognizers."""
import re
from functools import lru_cache

from presidio_analyzer import (
    AnalyzerEngine, EntityRecognizer, Pattern, PatternRecognizer, RecognizerRegistry, RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer, EmailRecognizer, PhoneRecognizer, SpacyRecognizer,
)
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from smishing import pii_rules as rules

LANGUAGE = "pt"
NLP_CONFIG = {
    "nlp_engine_name": "spacy",
    "models": [{"lang_code": LANGUAGE, "model_name": "pt_core_news_md"}],
    "ner_model_configuration": {
        "model_to_presidio_entity_mapping": {"PER": "PERSON"},
        "labels_to_ignore": ["LOC", "ORG", "MISC"],
    },
}
MARKERS = {
    "PERSON": "<NOME>",
    "PHONE_NUMBER": "<TELEFONE>",
    "EMAIL_ADDRESS": "<EMAIL>",
    "CREDIT_CARD": "<CARTAO>",
    "BR_CPF": "<CPF>",
    "ACCOUNT_NUMBER": "<CONTA>",
    "ONE_TIME_CODE": "<CODIGO>",
}
NOT_A_NAME = re.compile(
    r"(?i)\b(?:m[-_]?pesa|e-?mola|mola|ponto\s?(?:24)?|bci|bim|bank|sa|app|atm|nova|conta|valor|numero|número|nr|mand\w*|envi\w*|transf\w*|pod\w*|pe[cç]o|"
    r"problema|confirma\w*|dinheiro|saldo|bom|boa|ok|oky|prezad\w*|estimad\w*|cliente|client\w*|banco|millennium|esse|este|esta|aquele|caro|vem)\b"
)


NEXT_WORD = re.compile(r" ([^\W\d_]{2,})")
PREVIOUS_WORD = re.compile(r"([^\W\d_]{2,}) $")


def _grow(text, start, end):
    """Extend a name over neighbouring words written in the same case."""
    same_case = str.isupper if text[start:end].isupper() else str.istitle
    for _ in range(3):
        before = PREVIOUS_WORD.search(text[:start])
        if before and same_case(before[1]) and not NOT_A_NAME.search(before[1]):
            start = before.start(1)
        after = NEXT_WORD.match(text, end)
        if after and same_case(after[1]) and not NOT_A_NAME.search(after[1]):
            end = after.end(1)
    return start, end


class CpfRecognizer(PatternRecognizer):
    def __init__(self):
        super().__init__(
            supported_entity="BR_CPF",
            supported_language=LANGUAGE,
            patterns=[Pattern("cpf", rules.CPF.pattern, 0.5)],
        )

    def validate_result(self, pattern_text):
        return rules._valid_cpf(pattern_text)


class CuedRecognizer(EntityRecognizer):
    """Finds an entity by the words before it and reports only the captured group."""

    def __init__(self, entity, pattern, score):
        self.pattern, self.score = pattern, score
        super().__init__([entity], supported_language=LANGUAGE, name=f"Cued{entity}")

    def load(self):
        pass

    def analyze(self, text, entities, nlp_artifacts=None):
        return [
            RecognizerResult(self.supported_entities[0], *m.span(m.lastindex), self.score)
            for m in self.pattern.finditer(text)
        ]


class NameRecognizer(SpacyRecognizer):
    def __init__(self):
        super().__init__(supported_language=LANGUAGE, supported_entities=["PERSON"])

    def analyze(self, text, entities, nlp_artifacts=None):
        found = super().analyze(text, entities, nlp_artifacts)
        names = [r for r in found if not NOT_A_NAME.search(text[r.start:r.end])]
        for r in names:
            r.start, r.end = _grow(text, r.start, r.end)
        return names


def _pattern(entity, regex, score):
    return PatternRecognizer(
        supported_entity=entity, supported_language=LANGUAGE,
        patterns=[Pattern(entity.lower(), regex, score)], global_regex_flags=re.IGNORECASE,
    )


@lru_cache(maxsize=1)
def engines():
    registry = RecognizerRegistry(supported_languages=[LANGUAGE])
    agent = re.compile(r"(?:\d\s?-\s)([^\W\d_]+(?: [^\W\d_]+){0,4})(?= aos\b)")
    for recognizer in (
        EmailRecognizer(supported_language=LANGUAGE),
        CreditCardRecognizer(supported_language=LANGUAGE),
        PhoneRecognizer(supported_language=LANGUAGE, supported_regions=["MZ", "BR", "PT"]),
        _pattern("PHONE_NUMBER", rules.MZ_PHONE.pattern, 0.9),
        _pattern("PHONE_NUMBER", rules.BR_PHONE.pattern, 0.8),
        _pattern("ACCOUNT_NUMBER", rules.LONG_NUMBER.pattern, 0.3),
        _pattern("LINK", rules.URL.pattern, 1.0),
        CpfRecognizer(),
        CuedRecognizer("ONE_TIME_CODE", rules.CODE, 0.95),
        CuedRecognizer("PERSON", rules.NAME, 0.9),
        CuedRecognizer("PERSON", agent, 0.9),
        NameRecognizer(),
    ):
        registry.add_recognizer(recognizer)
    nlp = NlpEngineProvider(nlp_configuration=NLP_CONFIG).create_engine()
    return AnalyzerEngine(registry=registry, nlp_engine=nlp, supported_languages=[LANGUAGE]), AnonymizerEngine()


OPERATORS = {entity: OperatorConfig("replace", {"new_value": marker}) for entity, marker in MARKERS.items()}
OPERATORS["LINK"] = OperatorConfig("custom", {"lambda": lambda url: rules.URL.sub(rules._mask_url, url)})


def find(text, artifacts=None):
    analyzer, _ = engines()
    return analyzer.analyze(text, language=LANGUAGE, nlp_artifacts=artifacts)


def mask(text, artifacts=None):
    """Replace personal data with typed markers. Amounts and link domains are kept."""
    return engines()[1].anonymize(text, find(text, artifacts), OPERATORS).text


def mask_many(texts):
    nlp = engines()[0].nlp_engine
    return [mask(text, artifacts) for text, artifacts in nlp.process_batch(texts, LANGUAGE)]
