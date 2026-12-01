"""Peptide identity and canonical structures used by the released models."""
import hashlib
import json
import re
import pandas as pd
from rdkit import Chem

AA = "ACDEFGHIKLMNPQRSTVWY"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()

def normalize_sequence(value):
    if pd.isna(value):
        raise ValueError("missing_sequence")
    sequence = re.sub(r"\s+", "", str(value)).upper()
    if not sequence:
        raise ValueError("empty_sequence")
    invalid = sorted(set(sequence) - set(AA))
    if invalid:
        raise ValueError("unsupported_residues:" + "".join(invalid))
    return sequence

def peptide_structure(sequence, modification="", original_smiles=""):
    """L-residues; neutral RDKit convention, free termini unless explicitly modified.

    Supported explicit modifications are N-acetyl and C-amide (semicolon separated).
    Unknown modifications never get discarded. Input SMILES must match the expected
    complete chemical graph including stereochemistry, otherwise it is quarantined.
    """
    sequence = normalize_sequence(sequence)
    modification = "" if pd.isna(modification) else str(modification).strip()
    mods = {m.strip().lower() for m in modification.split(";") if m.strip()}
    aliases = {"n-acetyl": "n-acetyl", "n_acetyl": "n-acetyl", "c-amide": "c-amide", "c_amide": "c-amide"}
    if mods - aliases.keys():
        raise ValueError("unsupported_modification:" + modification)
    mods = {aliases[m] for m in mods}
    mol = Chem.MolFromSequence(sequence, sanitize=True, flavor=0)
    if mol is None:
        raise ValueError("structure_generation_failed")
    if mods:
        n_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetPDBResidueInfo() and a.GetPDBResidueInfo().GetResidueNumber() == 1 and a.GetPDBResidueInfo().GetName().strip() == "N")
        rw = Chem.RWMol(mol)
        if "n-acetyl" in mods:
            ac = rw.AddAtom(Chem.Atom(6)); methyl = rw.AddAtom(Chem.Atom(6)); oxygen = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(n_idx, ac, Chem.BondType.SINGLE)
            rw.AddBond(ac, methyl, Chem.BondType.SINGLE); rw.AddBond(ac, oxygen, Chem.BondType.DOUBLE)
        if "c-amide" in mods:
            oxygen = next(a.GetIdx() for a in mol.GetAtoms() if a.GetPDBResidueInfo() and a.GetPDBResidueInfo().GetName().strip() == "OXT")
            rw.ReplaceAtom(oxygen, Chem.Atom(7))
        mol = rw.GetMol(); Chem.SanitizeMol(mol)
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if original_smiles and not pd.isna(original_smiles):
        supplied = Chem.MolFromSmiles(str(original_smiles))
        if supplied is None:
            raise ValueError("invalid_supplied_smiles")
        if Chem.MolToSmiles(supplied, canonical=True, isomericSmiles=True) != smiles:
            raise ValueError("sequence_structure_mismatch")
    return smiles
