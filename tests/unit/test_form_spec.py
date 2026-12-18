# TYPE DE TEST : WHITE BOX (unitaire) : generation du formulaire a partir de input_schema (form_spec.py).
import base64

import pytest

from form_spec import build_payload, encode_value, field_widgets, format_metric, missing_required, param_widgets

FIELDS = [
    {"name": "title", "type": "text", "label": "Titre", "help": "aide"},
    {"name": "age", "type": "integer", "min": 0, "max": 120, "default": 30},
    {"name": "income", "type": "number", "min": 0, "max": 1e6},
    {"name": "city", "type": "category", "values": ["Lyon", "Paris"], "default": "Paris"},
    {"name": "photo", "type": "image", "required": False},
]


def test_one_widget_per_field_with_right_kind():
    kinds = {w.name: w.kind for w in field_widgets(FIELDS)}
    assert kinds == {"title": "textarea", "age": "int", "income": "float", "city": "select", "photo": "file"}


def test_widget_keeps_schema_details():
    by_name = {w.name: w for w in field_widgets(FIELDS)}
    assert by_name["title"].label == "Titre" and by_name["title"].help == "aide"
    assert by_name["income"].label == "income"  # sans label : le nom du champ
    assert by_name["city"].options == ("Lyon", "Paris") and by_name["city"].default == "Paris"
    assert by_name["age"].min == 0 and by_name["age"].max == 120
    assert by_name["photo"].required is False


def test_unknown_field_type_is_refused():
    with pytest.raises(ValueError, match="non gere"):
        field_widgets([{"name": "x", "type": "audio"}])


def test_param_widgets():
    widgets = param_widgets([
        {"name": "threshold", "type": "number", "min": 0, "max": 1, "default": 0.3, "step": 0.05, "label": "Seuil"},
        {"name": "top_k", "type": "integer", "min": 1, "max": 10, "default": 3},
    ])
    assert [(w.kind, w.default) for w in widgets] == [("float", 0.3), ("int", 3)]
    assert widgets[0].step == 0.05


def test_encode_values():
    by_name = {w.name: w for w in field_widgets(FIELDS)}
    assert encode_value(by_name["age"], 41.0) == 41 and isinstance(encode_value(by_name["age"], 41.0), int)
    assert encode_value(by_name["income"], 3) == 3.0
    assert encode_value(by_name["title"], "") is None
    assert encode_value(by_name["photo"], None) is None
    assert base64.b64decode(encode_value(by_name["photo"], b"\x89PNG")) == b"\x89PNG"  # image -> base64


def test_payload_drops_empty_fields():
    widgets = field_widgets(FIELDS)
    payload = build_payload(widgets, {"title": "hello", "age": 20, "income": 5.5, "city": "Lyon", "photo": None})
    assert payload == {"title": "hello", "age": 20, "income": 5.5, "city": "Lyon"}


def test_missing_required_ignores_optional_and_defaulted_fields():
    widgets = field_widgets(FIELDS)
    # titre et revenu sont obligatoires et sans defaut ; age/ville ont un defaut ; photo est optionnelle
    assert missing_required(widgets, {}) == ["Titre", "income"]
    assert missing_required(widgets, {"title": "x", "income": 1}) == []


@pytest.mark.parametrize("value,expected", [(0.58951, "0.590"), (745.0, "745"), (1.0, "1.000"), (0.0, "0.000")])
def test_format_metric(value, expected):
    assert format_metric(value) == expected
