import pytest

from smishing.normalize import normalize
from smishing.pii import mask as presidio_mask
from smishing.pii_rules import mask as rules_mask


@pytest.mark.parametrize("raw, expected", [
    ("mаnda o valor", "manda o valor"),
    ("man\u200bda o valor", "manda o valor"),
    ("m4nda o v4lor", "manda o valor"),
    ("m a n d a dinheiro", "manda dinheiro"),
    ("Ponto 24 e 500MT às 10", "Ponto 24 e 500MT às 10"),
    ("Confirmado AGH0ARBU8N7.", "Confirmado AGH0ARBU8N7."),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("manda para 840000000", "manda para <TELEFONE>"),
    ("liga +258 84 000 0000", "liga <TELEFONE>"),
    ("em nome de Edmilson Teste", "em nome de <NOME>"),
    ("cpf 529.982.247-25", "cpf <CPF>"),
    ("cartao 4111 1111 1111 1111", "cartao <CARTAO>"),
    ("codigo: 123456", "codigo: <CODIGO>"),
    ("escreva a ana@example.com", "escreva a <EMAIL>"),
    ("veja https://example.com/u/ana?id=9", "veja <LINK:example.com>"),
    ("recebeste 1,200.00MT", "recebeste 1,200.00MT"),
])
@pytest.mark.parametrize("mask", [presidio_mask, rules_mask])
def test_mask(mask, raw, expected):
    assert mask(raw) == expected


def test_presidio_finds_names_without_a_cue():
    assert presidio_mask("Mano Pedro, sou eu Carlos").count("<NOME>") == 2


def test_service_names_are_kept():
    assert "Ponto24" in presidio_mask("Transferencia efectuada com sucesso. Ponto24.")
