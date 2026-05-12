import logging
from types import SimpleNamespace

import pytest

rdkit = pytest.importorskip("rdkit")
pytest.importorskip("pubchempy")

from core.conversion_utils import (
    ConversionResult,
    PubChemLookupResult,
    convert_representation,
    lookup_pubchem_by_cid,
    lookup_pubchem_by_iupac_name,
)


def test_convert_smiles_to_inchi_success() -> None:
    result = convert_representation("CCO", "smiles", "inchi")
    assert isinstance(result, ConversionResult)
    assert result.success is True
    assert result.output_value is not None
    assert result.output_value.startswith("InChI=")


def test_convert_smiles_to_formula_success() -> None:
    result = convert_representation("CCO", "smiles", "formula")
    assert result.success is True
    assert result.output_value == "C2H6O"


def test_convert_invalid_input_never_crashes() -> None:
    result = convert_representation("not_a_molecule", "smiles", "inchi")
    assert result.success is False
    assert result.error is not None


def test_convert_inchikey_input_rejected() -> None:
    result = convert_representation("LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "inchikey", "smiles")
    assert result.success is False
    assert "not directly convertible" in (result.error or "")


def test_lookup_by_iupac_name_success(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(
        cid=702,
        iupac_name="ethanol",
        canonical_smiles="CCO",
        inchi="InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
        inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        molecular_formula="C2H6O",
    )

    monkeypatch.setattr(
        "core.conversion_utils.pcp.get_compounds",
        lambda name, namespace: [fake],
    )

    result = lookup_pubchem_by_iupac_name("ethanol")
    assert isinstance(result, PubChemLookupResult)
    assert result.success is True
    assert result.cid == 702


def test_lookup_by_iupac_name_missing_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("core.conversion_utils.pcp.get_compounds", lambda *_: [])
    result = lookup_pubchem_by_iupac_name("no-such-compound")
    assert result.success is False
    assert result.error == "No PubChem result found"


def test_lookup_by_cid_success(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(
        cid=2244,
        iupac_name="propan-2-one",
        canonical_smiles="CC(=O)C",
        inchi="InChI=1S/C3H6O/c1-3(2)4/h1-2H3",
        inchikey="CSCPPACGZOOCGX-UHFFFAOYSA-N",
        molecular_formula="C3H6O",
    )
    monkeypatch.setattr("core.conversion_utils.pcp.Compound.from_cid", lambda cid: fake)

    result = lookup_pubchem_by_cid(2244)
    assert result.success is True
    assert result.iupac_name == "propan-2-one"


def test_lookup_by_cid_invalid_input() -> None:
    result = lookup_pubchem_by_cid(0)
    assert result.success is False
    assert "positive integer" in (result.error or "")


def test_lookup_logging_for_invalid_name(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)
    result = lookup_pubchem_by_iupac_name("")
    assert result.success is False
    assert "Invalid IUPAC name" in caplog.text
