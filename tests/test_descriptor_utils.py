import logging

import pytest

rdkit = pytest.importorskip("rdkit")
Chem = rdkit.Chem

from core.descriptor_utils import (
    MolecularDescriptors,
    compute_descriptors,
    descriptors_to_dict,
)


def test_compute_descriptors_ethanol() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None

    desc = compute_descriptors(mol)

    assert isinstance(desc, MolecularDescriptors)
    assert desc.h_bond_donors == 1
    assert desc.h_bond_acceptors == 1
    assert desc.ring_count == 0
    assert desc.aromatic_ring_count == 0
    assert desc.heavy_atom_count == 3
    assert desc.tpsa == pytest.approx(20.23, abs=0.05)


def test_compute_descriptors_benzene() -> None:
    mol = Chem.MolFromSmiles("c1ccccc1")
    assert mol is not None

    desc = compute_descriptors(mol)

    assert desc.ring_count == 1
    assert desc.aromatic_ring_count == 1
    assert desc.heavy_atom_count == 6


def test_compute_descriptors_invalid_type_raises() -> None:
    with pytest.raises(TypeError):
        compute_descriptors("CCO")  # type: ignore[arg-type]


def test_compute_descriptors_empty_molecule_raises() -> None:
    empty_mol = Chem.Mol()
    with pytest.raises(ValueError):
        compute_descriptors(empty_mol)


def test_descriptors_to_dict() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    desc = compute_descriptors(mol)

    result = descriptors_to_dict(desc)

    assert result["h_bond_donors"] == 1
    assert result["heavy_atom_count"] == 3


def test_descriptors_to_dict_invalid_type_raises() -> None:
    with pytest.raises(TypeError):
        descriptors_to_dict(object())  # type: ignore[arg-type]


def test_logging_emits_for_errors(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)
    with pytest.raises(TypeError):
        compute_descriptors(None)  # type: ignore[arg-type]
    assert "Invalid molecule input type" in caplog.text
