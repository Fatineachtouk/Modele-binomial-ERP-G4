import ast
import importlib.util
import xml.etree.ElementTree as ET

from pathlib import Path

ADDON = (
    Path(__file__).resolve().parents[1]
    / "odoo_addons/cours_derives"
)

spec = importlib.util.spec_from_file_location(
    "wizard_helpers",
    ADDON / "models/wizard_helpers.py"
)

helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


def test_prefill():

    result = helpers.pick_params({
        "S0": 100,
        "K": 110,
        "T": 1,
        "r": 0.05,
        "sigma": 0.2,
        "nb_pas": 500,
        "option_type": "put",
        "style_option": "americaine",
    })

    assert result["spot"] == 100
    assert result["strike"] == 110
    assert result["american"] is True
    assert result["n_steps"] == 500


def test_zero_rate():

    assert helpers.pick_params({"r": 0})["rate"] == 0


def test_negative_rate():

    assert helpers.pick_params({"r": -0.01})["rate"] == -0.01


def test_european_option():

    result = helpers.pick_params({
        "style_option": "europeenne"
    })

    assert result["american"] is False


def test_python_syntax():

    for name in (
        "option.py",
        "ia_wizard.py",
        "sweep_wizard.py",
        "wizard_helpers.py"
    ):

        ast.parse(
            (ADDON / "models" / name).read_text(encoding="utf-8")
        )


def test_xml_syntax():

    for name in (
        "derives_views.xml",
        "ia_wizard_views.xml",
        "sweep_wizard_views.xml"
    ):

        assert ET.parse(ADDON / "views" / name).getroot().tag == "odoo"


def test_form_buttons():

    root = ET.parse(
        ADDON / "views/derives_views.xml"
    ).getroot()

    names = [b.get("name") for b in root.iter("button")]

    assert "action_open_ia" in names
    assert "action_open_sweep" in names
