"""Tests S5 Yasmine : integration IA dans Odoo."""
import importlib.util
import ast
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "odoo_addons" / "cours_derives"


def _load_inference():
    spec = importlib.util.spec_from_file_location(
        "ia_inference",
        ADDON / "models" / "ia_inference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inference_python_syntax():
    path = ADDON / "models" / "ia_inference.py"
    ast.parse(path.read_text(encoding="utf-8"))


def test_wizard_python_syntax():
    path = ADDON / "models" / "ia_wizard.py"
    ast.parse(path.read_text(encoding="utf-8"))


def test_domain_valid():
    inference = _load_inference()
    assert inference.domain_warnings(
        100, 100, 1, 0.05, 0.2
    ) == []


def test_domain_invalid():
    inference = _load_inference()
    assert len(inference.domain_warnings(
        100, 100, 1, 0.05, 0.9
    )) == 1


def test_missing_model(tmp_path):
    inference = _load_inference()
    with pytest.raises(FileNotFoundError):
        inference.load_model(tmp_path / "missing.json")


def test_inference_with_test_weights(tmp_path):
    inference = _load_inference()

    weights = {
        "mean": [0, 0, 0, 0, 0],
        "scale": [1, 1, 1, 1, 1],
        "layers": [
            {
                "W": [[0], [0], [0], [0], [0]],
                "b": [0.06]
            }
        ]
    }

    path = tmp_path / "test_model.json"
    path.write_text(json.dumps(weights), encoding="utf-8")

    loaded = inference.load_model(path)

    price = inference.predict_price(
        100, 100, 1, 0.05, 0.2, "put", loaded
    )

    assert price == pytest.approx(6.0)


def test_wizard_xml():
    root = ET.parse(
        ADDON / "views" / "ia_wizard_views.xml"
    ).getroot()

    assert root.tag == "odoo"


def test_wizard_button():
    root = ET.parse(
        ADDON / "views" / "ia_wizard_views.xml"
    ).getroot()

    assert any(
        b.get("name") == "action_compute_ia"
        for b in root.iter("button")
    )


def test_manifest_registration():
    manifest = ast.literal_eval(
        (ADDON / "__manifest__.py").read_text(
            encoding="utf-8-sig"
        )
    )

    assert "views/ia_wizard_views.xml" in manifest["data"]


def test_wizard_import():
    content = (
        ADDON / "models" / "__init__.py"
    ).read_text(encoding="utf-8-sig")

    assert "from . import ia_wizard" in content
