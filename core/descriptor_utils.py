"""Utilities for computing core molecular descriptors with RDKit.

This module intentionally operates on pre-built RDKit ``Mol`` objects to remain
compatible with shared molecule parsing/validation utilities (e.g.
``molecule_utils.py``) and to avoid duplicating parsing logic.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MolecularDescriptors:
    """Container for commonly used molecular descriptors.

    Attributes:
        logp: Crippen LogP estimate.
        tpsa: Topological polar surface area.
        h_bond_donors: Number of hydrogen bond donors.
        h_bond_acceptors: Number of hydrogen bond acceptors.
        rotatable_bonds: Number of rotatable bonds.
        ring_count: Total number of rings.
        aromatic_ring_count: Number of aromatic rings.
        heavy_atom_count: Number of heavy (non-hydrogen) atoms.
    """

    logp: float
    tpsa: float
    h_bond_donors: int
    h_bond_acceptors: int
    rotatable_bonds: int
    ring_count: int
    aromatic_ring_count: int
    heavy_atom_count: int


def compute_descriptors(mol: Chem.Mol) -> MolecularDescriptors:
    """Compute a core set of molecular descriptors for an RDKit molecule.

    Args:
        mol: A valid RDKit ``Chem.Mol`` object. Molecule creation/parsing should
            be handled by shared utilities (for example ``molecule_utils.py``)
            before calling this function.

    Returns:
        A :class:`MolecularDescriptors` instance with the calculated values.

    Raises:
        TypeError: If ``mol`` is not an RDKit molecule.
        ValueError: If ``mol`` is empty/invalid for descriptor calculation.
        RuntimeError: If RDKit raises while computing descriptors.
    """

    if not isinstance(mol, Chem.Mol):
        logger.error("Invalid molecule input type: %s", type(mol).__name__)
        raise TypeError("mol must be an RDKit Chem.Mol instance")

    if mol.GetNumAtoms() == 0:
        logger.error("Empty molecule provided for descriptor calculation")
        raise ValueError("mol must contain at least one atom")

    try:
        descriptors = MolecularDescriptors(
            logp=float(Descriptors.MolLogP(mol)),
            tpsa=float(rdMolDescriptors.CalcTPSA(mol)),
            h_bond_donors=int(Lipinski.NumHDonors(mol)),
            h_bond_acceptors=int(Lipinski.NumHAcceptors(mol)),
            rotatable_bonds=int(Lipinski.NumRotatableBonds(mol)),
            ring_count=int(rdMolDescriptors.CalcNumRings(mol)),
            aromatic_ring_count=int(rdMolDescriptors.CalcNumAromaticRings(mol)),
            heavy_atom_count=int(rdMolDescriptors.CalcNumHeavyAtoms(mol)),
        )
    except Exception as exc:  # pragma: no cover - defensive branch
        logger.exception("Failed to compute descriptors: %s", exc)
        raise RuntimeError("Descriptor computation failed") from exc

    logger.debug("Computed descriptors: %s", descriptors)
    return descriptors


def descriptors_to_dict(descriptors: MolecularDescriptors) -> dict[str, Any]:
    """Convert a :class:`MolecularDescriptors` object into a plain dictionary.

    Args:
        descriptors: Structured descriptor values.

    Returns:
        Dictionary representation suitable for serialization.

    Raises:
        TypeError: If ``descriptors`` is not a :class:`MolecularDescriptors`.
    """

    if not isinstance(descriptors, MolecularDescriptors):
        logger.error("Invalid descriptor container type: %s", type(descriptors).__name__)
        raise TypeError("descriptors must be a MolecularDescriptors instance")

    result = {
        "logp": descriptors.logp,
        "tpsa": descriptors.tpsa,
        "h_bond_donors": descriptors.h_bond_donors,
        "h_bond_acceptors": descriptors.h_bond_acceptors,
        "rotatable_bonds": descriptors.rotatable_bonds,
        "ring_count": descriptors.ring_count,
        "aromatic_ring_count": descriptors.aromatic_ring_count,
        "heavy_atom_count": descriptors.heavy_atom_count,
    }
    logger.debug("Converted descriptors to dict: %s", result)
    return result


"""
Example usage:

    from molecule_utils import mol_from_smiles
    from core.descriptor_utils import compute_descriptors, descriptors_to_dict

    mol = mol_from_smiles("CCO")
    descriptors = compute_descriptors(mol)
    data = descriptors_to_dict(descriptors)
    print(data)
"""
