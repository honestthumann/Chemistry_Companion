"""Utilities for converting and looking up chemical representations.

This module provides safe conversion helpers among SMILES, InChI, InChIKey,
and molecular formula using RDKit, along with optional PubChem lookup helpers
implemented with PubChemPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Literal

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

import pubchempy as pcp

logger = logging.getLogger(__name__)

ChemicalFormat = Literal["smiles", "inchi", "inchikey", "formula"]


@dataclass(frozen=True)
class ConversionResult:
    """Result container for internal representation conversions.

    Attributes:
        success: Whether the conversion succeeded.
        input_value: Original input string.
        input_format: Input format identifier.
        output_format: Output format identifier.
        output_value: Converted output string when successful.
        error: Error message when conversion fails.
    """

    success: bool
    input_value: str
    input_format: ChemicalFormat
    output_format: ChemicalFormat
    output_value: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class PubChemLookupResult:
    """Result container for PubChem lookup operations.

    Attributes:
        success: Whether a PubChem compound was found.
        query: Lookup query (IUPAC name or CID).
        query_type: Type of query used.
        cid: PubChem CID if found.
        iupac_name: IUPAC name if available.
        smiles: Canonical SMILES if available.
        inchi: InChI if available.
        inchikey: InChIKey if available.
        molecular_formula: Molecular formula if available.
        error: Error message on failure.
    """

    success: bool
    query: str
    query_type: Literal["iupac_name", "cid"]
    cid: int | None = None
    iupac_name: str | None = None
    smiles: str | None = None
    inchi: str | None = None
    inchikey: str | None = None
    molecular_formula: str | None = None
    error: str | None = None


def _molecule_from_text(value: str, input_format: ChemicalFormat) -> Chem.Mol | None:
    """Parse a molecule from text format into an RDKit molecule."""

    if input_format == "smiles":
        return Chem.MolFromSmiles(value)
    if input_format == "inchi":
        return Chem.MolFromInchi(value)
    logger.warning("Unsupported parser for input format: %s", input_format)
    return None


def convert_representation(
    value: str,
    input_format: ChemicalFormat,
    output_format: ChemicalFormat,
) -> ConversionResult:
    """Convert a molecular representation between supported formats.

    Notes:
        InChIKey and molecular formula are one-way outputs in this utility and
        cannot be reliably used as direct inputs for structural conversion.
    """

    if not isinstance(value, str) or not value.strip():
        logger.error("Empty or invalid input for conversion")
        return ConversionResult(
            success=False,
            input_value=value if isinstance(value, str) else "",
            input_format=input_format,
            output_format=output_format,
            error="Input value must be a non-empty string",
        )

    if input_format == output_format:
        return ConversionResult(
            success=True,
            input_value=value,
            input_format=input_format,
            output_format=output_format,
            output_value=value,
        )

    if input_format in {"inchikey", "formula"}:
        logger.error("Unsupported input format for RDKit parsing: %s", input_format)
        return ConversionResult(
            success=False,
            input_value=value,
            input_format=input_format,
            output_format=output_format,
            error=f"Input format '{input_format}' is not directly convertible",
        )

    mol = _molecule_from_text(value, input_format)
    if mol is None or mol.GetNumAtoms() == 0:
        logger.error("Failed to parse molecule from %s: %s", input_format, value)
        return ConversionResult(
            success=False,
            input_value=value,
            input_format=input_format,
            output_format=output_format,
            error=f"Could not parse molecule from {input_format}",
        )

    try:
        if output_format == "smiles":
            output_value = Chem.MolToSmiles(mol)
        elif output_format == "inchi":
            output_value = Chem.MolToInchi(mol)
        elif output_format == "inchikey":
            output_value = Chem.MolToInchiKey(mol)
        elif output_format == "formula":
            output_value = rdMolDescriptors.CalcMolFormula(mol)
        else:
            logger.error("Unsupported output format: %s", output_format)
            return ConversionResult(
                success=False,
                input_value=value,
                input_format=input_format,
                output_format=output_format,
                error=f"Unsupported output format '{output_format}'",
            )
    except Exception as exc:  # pragma: no cover
        logger.exception("Conversion failure from %s to %s", input_format, output_format)
        return ConversionResult(
            success=False,
            input_value=value,
            input_format=input_format,
            output_format=output_format,
            error=f"Conversion failed: {exc}",
        )

    return ConversionResult(
        success=True,
        input_value=value,
        input_format=input_format,
        output_format=output_format,
        output_value=output_value,
    )


def _result_from_compound(
    compound: pcp.Compound,
    *,
    query: str,
    query_type: Literal["iupac_name", "cid"],
) -> PubChemLookupResult:
    """Build a structured lookup result from a PubChemPy compound object."""

    return PubChemLookupResult(
        success=True,
        query=query,
        query_type=query_type,
        cid=getattr(compound, "cid", None),
        iupac_name=getattr(compound, "iupac_name", None),
        smiles=getattr(compound, "canonical_smiles", None),
        inchi=getattr(compound, "inchi", None),
        inchikey=getattr(compound, "inchikey", None),
        molecular_formula=getattr(compound, "molecular_formula", None),
    )


def lookup_pubchem_by_iupac_name(iupac_name: str) -> PubChemLookupResult:
    """Lookup PubChem metadata using an IUPAC name."""

    if not isinstance(iupac_name, str) or not iupac_name.strip():
        logger.error("Invalid IUPAC name for PubChem lookup")
        return PubChemLookupResult(
            success=False,
            query=iupac_name if isinstance(iupac_name, str) else "",
            query_type="iupac_name",
            error="IUPAC name must be a non-empty string",
        )

    try:
        compounds = pcp.get_compounds(iupac_name, "name")
    except Exception as exc:
        logger.exception("PubChem lookup failed for IUPAC name: %s", iupac_name)
        return PubChemLookupResult(
            success=False,
            query=iupac_name,
            query_type="iupac_name",
            error=f"PubChem lookup failed: {exc}",
        )

    if not compounds:
        logger.info("No PubChem compounds found for IUPAC name: %s", iupac_name)
        return PubChemLookupResult(
            success=False,
            query=iupac_name,
            query_type="iupac_name",
            error="No PubChem result found",
        )

    return _result_from_compound(compounds[0], query=iupac_name, query_type="iupac_name")


def lookup_pubchem_by_cid(cid: int) -> PubChemLookupResult:
    """Lookup PubChem metadata using a CID."""

    if not isinstance(cid, int) or cid <= 0:
        logger.error("Invalid CID for PubChem lookup: %s", cid)
        return PubChemLookupResult(
            success=False,
            query=str(cid),
            query_type="cid",
            error="CID must be a positive integer",
        )

    try:
        compound = pcp.Compound.from_cid(cid)
    except Exception as exc:
        logger.exception("PubChem lookup failed for CID: %s", cid)
        return PubChemLookupResult(
            success=False,
            query=str(cid),
            query_type="cid",
            error=f"PubChem lookup failed: {exc}",
        )

    if compound is None:
        logger.info("No PubChem compound found for CID: %s", cid)
        return PubChemLookupResult(
            success=False,
            query=str(cid),
            query_type="cid",
            error="No PubChem result found",
        )

    return _result_from_compound(compound, query=str(cid), query_type="cid")
