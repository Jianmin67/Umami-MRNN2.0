"""Real ESM2-650M and PeptideCLM-large encoders for new entities."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch
from contextlib import nullcontext

class InputCoverageError(ValueError):
    """A row cannot be encoded completely; never truncate or drop it."""


def masked_mean(hidden, mask):
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)

def _load_clm(path):
    # Only code reviewed and hashed by 02_prepare_weights can execute here.
    audit_path=path/'code_audit.json'
    if not audit_path.exists():
        raise FileNotFoundError(f'Missing local encoder code manifest: {audit_path}')
    audit=json.loads(audit_path.read_text(encoding='utf-8-sig'))
    for name,digest in audit['sha256'].items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Audited custom code changed: {path/name}')
    package_name='_umami_'+path.name
    if package_name not in sys.modules:
        package_spec=importlib.util.spec_from_file_location(package_name,path/'__init__.py',submodule_search_locations=[str(path)])
        package=importlib.util.module_from_spec(package_spec)
        sys.modules[package_name]=package
        package_spec.loader.exec_module(package)
    module=importlib.import_module(package_name+'.ChemPepMTR')
    model,info=module.MLM_model.from_pretrained(str(path),local_files_only=True,output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys'] or info['unexpected_keys']:
        raise RuntimeError(f'CLM checkpoint mismatch: {info}')
    # Nonpersistent rotary buffers must be deterministic config-derived values.
    for layer in model.model.transformer.blocks:
        layer.attn.rotary.rope_init()
    return model,info


def load_tokenizer(name,root):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    path=Path(root)/'weights'/'pretrained'/name
    config=json.loads((path/'config.json').read_text(encoding='utf-8-sig'))
    if name.startswith('esm2'):
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        limit=min(config['max_position_embeddings'],int(tok.model_max_length))
    else:
        tokconfig=json.loads((path/'tokenizer_config.json').read_text(encoding='utf-8-sig'))
        tok=PreTrainedTokenizerFast(tokenizer_file=str(path/'tokenizer.json'),
            pad_token='[PAD]',unk_token='[UNK]',cls_token='[CLS]',sep_token='[SEP]',mask_token='[MASK]',
            model_max_length=tokconfig['model_max_length'])
        limit=min(config['max_seq_len'],int(tok.model_max_length))
    return tok,limit

def tokenize_complete(tokenizer,texts,limit):
    encoded=tokenizer(texts,padding=True,truncation=False,return_tensors='pt',return_special_tokens_mask=True)
    lengths=encoded['attention_mask'].sum(1)
    bad=torch.where(lengths>limit)[0].tolist()
    if bad:
        raise InputCoverageError(f'Token limit {limit}; batch row lengths '+str({i:int(lengths[i]) for i in bad}))
    unknown=(encoded['input_ids']==tokenizer.unk_token_id).any(1)
    if unknown.any():
        raise InputCoverageError(f'Unknown tokens at batch rows {torch.where(unknown)[0].tolist()}')
    valid=encoded['attention_mask'].bool() & ~encoded.pop('special_tokens_mask').bool()
    for special_id in tokenizer.all_special_ids:
        valid &= encoded['input_ids']!=special_id
    if not valid.any(1).all():
        raise InputCoverageError('Empty molecular/residue input')
    return {'input_ids':encoded['input_ids'],'attention_mask':encoded['attention_mask'],'residue_mask':valid}

def equivalent_chemical_input(smiles,tokenizer,limit):
    """Preserve complete molecule when official tokenizer cannot encode a ring spelling.

    The official regex leaves adjacent ring numbers (e.g. indole '12') together,
    but its WordPiece vocabulary has no such piece. Keep canonical SMILES as the
    primary representation and try deterministic alternative atom-root traversals.
    Each candidate is parsed and its canonical isomeric identity must match.
    No tokenizer/vocabulary/chemical graph changes are made.
    """
    from rdkit import Chem
    original=Chem.MolFromSmiles(smiles)
    if original is None:
        raise InputCoverageError('Invalid SMILES')
    identity=Chem.MolToSmiles(original,canonical=True,isomericSmiles=True)
    def encodable(text):
        ids=tokenizer(text,add_special_tokens=True,truncation=False)['input_ids']
        return tokenizer.unk_token_id not in ids and len(ids)<=limit
    if encodable(smiles):
        return smiles,'canonical'
    for atom in range(original.GetNumAtoms()):
        alternate=Chem.MolToSmiles(original,canonical=False,isomericSmiles=True,rootedAtAtom=atom)
        if encodable(alternate):
            parsed=Chem.MolFromSmiles(alternate)
            if parsed is None or Chem.MolToSmiles(parsed,canonical=True,isomericSmiles=True)!=identity:
                raise ValueError('Equivalent SMILES identity check failed')
            return alternate,f'equivalent_rooted_atom_{atom}'
    # Multiple fused rings may need a different traversal, not merely another root.
    # Fixed identity-derived RNG gives reproducible whole-molecule enumerations.
    seed=int(hashlib.sha256(identity.encode()).hexdigest()[:8],16)%(2**31-1) or 1
    for index,alternate in enumerate(Chem.MolToRandomSmilesVect(original,512,randomSeed=seed,isomericSmiles=True)):
        if encodable(alternate):
            parsed=Chem.MolFromSmiles(alternate)
            if parsed is None or Chem.MolToSmiles(parsed,canonical=True,isomericSmiles=True)!=identity:
                raise ValueError('Equivalent SMILES identity check failed')
            return alternate,f'equivalent_seeded_traversal_{index}_seed_{seed}'
    raise InputCoverageError('No fully encodable deterministic equivalent SMILES within tokenizer limit')


def public_representation(root, frame, name, residues=False, device="cuda"):
    path = Path(root) / "weights" / "pretrained" / name
    tokenizer, limit = load_tokenizer(name, root)
    if name == "esm2_650m":
        from transformers import EsmModel
        encoder = EsmModel.from_pretrained(str(path), local_files_only=True, add_pooling_layer=False,
                                           attn_implementation="eager")
        texts = frame.canonical_sequence.tolist()
    else:
        encoder, _ = _load_clm(path)
        texts = frame.clm_input_smiles.tolist()
    encoder = encoder.to(device).eval()
    chunks = []
    batch_size = 1 if residues else 4
    mixed_precision = device == "cuda" and torch.cuda.is_bf16_supported()
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if mixed_precision else nullcontext()
    with torch.no_grad(), precision:
        for start in range(0, len(texts), batch_size):
            batch = tokenize_complete(tokenizer, texts[start:start+batch_size], limit)
            ids, attention, mask = [batch[k].to(device) for k in ("input_ids", "attention_mask", "residue_mask")]
            if name == "esm2_650m":
                hidden = encoder(input_ids=ids, attention_mask=attention).last_hidden_state
            else:
                core = encoder.model
                hidden = core.embed(ids)
                for block in core.transformer.blocks:
                    hidden = block(hidden, mask=attention)
                hidden = core.transformer.norm(hidden)
            if residues:
                chunks.append(hidden[0, mask[0]].float().cpu().numpy())
            else:
                chunks.append(masked_mean(hidden, mask).float().cpu().numpy())
    return chunks if residues else np.concatenate(chunks)
