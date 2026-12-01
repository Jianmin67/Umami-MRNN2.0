"""Frozen definition of the 1,196 peptide descriptors."""
import math
from collections import Counter
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from .data import AA,normalize_sequence,peptide_structure

VERSION = "aac-dpc-dde-ctd-20261029-v1"
CTD_SOURCE = "https://github.com/Superzchen/iFeature/tree/master/codes"
CTD_GROUPS = {
    "hydrophobicity_PRAM900101": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "hydrophobicity_ARGP820101": ("QSTNGDE", "RAHCKMV", "LYPFIW"),
    "hydrophobicity_ZIMJ680101": ("QNGSWTDERA", "HMCKV", "LPFYI"),
    "hydrophobicity_PONP930101": ("KPDESNQT", "GRHA", "YMFWLCVI"),
    "hydrophobicity_CASG920101": ("KDEQPSRNTG", "AHYMLV", "FIWC"),
    "hydrophobicity_ENGD860101": ("RDKENQHYP", "SGTAW", "CVLIMF"),
    "hydrophobicity_FASG890101": ("KERSQD", "NTPG", "AYHWVMFLIC"),
    "normwaalsvolume": ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondarystruct": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solventaccess": ("ALFCGIVW", "RKQEND", "MSPTHY"),
}
CODONS = dict(zip(AA, [4, 2, 2, 2, 2, 4, 2, 3, 2, 6, 1, 2, 4, 2, 6, 6, 4, 4, 1, 2]))
KD = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
PAIRS = [a + b for a in AA for b in AA]
RDKIT_NAMES = ["MolWt", "ExactMolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds", "RingCount", "NumAromaticRings", "NumAliphaticRings", "HeavyAtomCount", "NHOHCount", "NOCount", "FractionCSP3", "LabuteASA", "BalabanJ"]


def core_descriptors(sequence):
    sequence = normalize_sequence(sequence); length = len(sequence)
    counts = Counter(sequence); pairs = Counter(sequence[i:i+2] for i in range(length - 1))
    values = [counts[a] / length for a in AA]
    names = ["AAC_" + a for a in AA]
    dc = np.array([pairs[p] / (length - 1) if length > 1 else 0.0 for p in PAIRS])
    values.extend(dc); names.extend("DPC_" + p for p in PAIRS)
    tm = np.array([CODONS[p[0]] * CODONS[p[1]] / (61.0 ** 2) for p in PAIRS])
    # DDE is undefined at L=1: explicit zero representation + dde_defined flag
    # in the supplemental descriptors; raw core users must read this metadata.
    dde = (dc - tm) / np.sqrt(tm * (1-tm) / (length-1)) if length > 1 else np.zeros(400)
    values.extend(dde); names.extend("DDE_" + p for p in PAIRS)
    for prop, groups in CTD_GROUPS.items():
        membership = {a: g for g, letters in enumerate(groups) for a in letters}
        encoded = np.array([membership[a] for a in sequence])
        for g in range(3):
            values.append(float(np.sum(encoded == g)) / length); names.append(f"CTD_{prop}_C{g+1}")
        for a, b in ((0, 1), (0, 2), (1, 2)):
            transitions = np.sum(((encoded[:-1] == a) & (encoded[1:] == b)) | ((encoded[:-1] == b) & (encoded[1:] == a)))
            values.append(float(transitions) / (length-1) if length > 1 else 0.0); names.append(f"CTD_{prop}_T{a+1}{b+1}")
        for g in range(3):
            positions = np.flatnonzero(encoded == g) + 1
            for percentile in (0, 25, 50, 75, 100):
                rank = max(1, math.floor(len(positions) * percentile / 100))
                values.append(float(positions[rank-1]) / length * 100 if len(positions) else 0.0)
                names.append(f"CTD_{prop}_D{g+1}_{percentile}")
    return np.asarray(values, dtype=np.float32), names


def sequence_features(sequence, smiles=None):
    core, names = core_descriptors(sequence); values = list(core); length = len(sequence)
    values += [length, float(length > 1), float(length > 1), np.mean([KD[a] for a in sequence]), sum(a in "FWY" for a in sequence)/length, sum(a in "KR" for a in sequence)/length, sum(a in "DE" for a in sequence)/length]
    names += ["length", "dpc_defined", "dde_defined", "mean_Kyte_Doolittle", "aromatic_fraction", "basic_KR_fraction", "acidic_DE_fraction"]
    for tag, window in (("N1", sequence[:1]), ("C1", sequence[-1:]), ("N3", sequence[:3]), ("C3", sequence[-3:])):
        values += [window.count(a)/len(window) for a in AA]; names += [tag + "_" + a for a in AA]
    mol = Chem.MolFromSmiles(smiles or peptide_structure(sequence))
    if mol is None:
        raise ValueError("Invalid complete peptide SMILES for descriptors")
    values += [float(getattr(Descriptors, name)(mol)) for name in RDKIT_NAMES]
    names += ["RDKit_" + name for name in RDKIT_NAMES]
    result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite descriptor: " + ",".join(np.asarray(names)[~np.isfinite(result)]))
    return result, names
