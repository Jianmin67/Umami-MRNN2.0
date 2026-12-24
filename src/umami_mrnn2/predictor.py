"""Inference and lookup of the associated out-of-fold and held-out predictions."""
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import digest, normalize_sequence, peptide_structure

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "model"


def parse_input(source, pool):
    known = {(r.sequence, r.canonical_smiles): r for r in pool.itertuples()}
    tokenizer = None
    rows = []
    for line, item in enumerate(source.to_dict("records"), start=2):
        try:
            seq = normalize_sequence(item["sequence"])
            supplied = item.get("smiles", "") or item.get("canonical_smiles", "")
            smiles = peptide_structure(seq, item.get("modification", ""), supplied)
            reference = known.get((seq, smiles))
            if reference is None:
                from .encoders import load_tokenizer, equivalent_chemical_input
                if tokenizer is None:
                    tokenizer, limit = load_tokenizer("clm_hybrid_large", ROOT)
                encoded, _ = equivalent_chemical_input(smiles, tokenizer, limit)
                sid = "query_" + digest([seq, smiles])[:24]
            else:
                sid = reference.sample_id
                encoded = reference.clm_input_smiles
            rows.append((sid, seq, smiles, encoded))
        except ValueError as exc:
            raise ValueError(f"input row {line}: {exc}") from exc
    fields = ["sample_id", "canonical_sequence", "canonical_smiles", "clm_input_smiles"]
    return pd.DataFrame(rows, columns=fields)


def load_classifier(checkpoint, device):
    """Load the original fit with the checkpoint installed on this computer."""
    from shutil import copyfileobj
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    from tabpfn import TabPFNClassifier

    # TabPFN 9.2 reads the path recorded on the fitting computer at load time.
    # Keep the distributed fit intact and rebase that one field in a temporary copy.
    checkpoint = checkpoint.resolve(strict=True)
    with TemporaryDirectory(prefix="pepfusion_") as temp:
        local = Path(temp) / "fit.tabpfn_fit"
        with ZipFile(MODEL / local.name) as src, ZipFile(local, "w") as dst:
            params = json.loads(src.read("init_params.json"))
            params["model_path"] = str(checkpoint)
            dst.writestr("init_params.json", json.dumps(params, ensure_ascii=True))
            for name in ("fitted_attrs.joblib", "executor_state.joblib"):
                with src.open(name) as reader, dst.open(name, "w") as writer:
                    copyfileobj(reader, writer, 1024 * 1024)
        return TabPFNClassifier.load_from_fit_state(local, device=device)


def score_new(frame, requested_device, config):
    import torch
    from .inputs import Inputs

    use_cuda = torch.cuda.is_available()
    device = ("cuda" if use_cuda else "cpu") if requested_device == "auto" else requested_device
    if device == "cuda" and not use_cuda:
        raise ValueError("CUDA is unavailable. Install a compatible CUDA build of PyTorch or select --device cpu.")
    required = [
        MODEL / "fit.tabpfn_fit", MODEL / "transform.joblib", MODEL / "platt.joblib",
        ROOT / config["checkpoint"],
        *(ROOT / "descriptors" / (n + ".npz") for n in ("descriptors", "esm2_650m", "clm_hybrid_large")),
    ]
    if frame.index.str.startswith("query_").any():
        required.extend(ROOT / "weights/pretrained" / name / "model.safetensors"
                        for name in ("esm2_650m", "clm_hybrid_large"))
    missing = next((path for path in required if not path.is_file()), None)
    if missing:
        raise FileNotFoundError(f"Missing {missing.relative_to(ROOT)}. Install the release weights with setup_weights.py.")

    print(f"Encoding {len(frame)} unique peptide(s) on {device} ...", flush=True)
    with threadpool_limits(limits=4):
        transform = joblib.load(MODEL / "transform.joblib")
        features = transform.transform(frame, raw=Inputs(device=device))
        classifier = load_classifier(ROOT / config["checkpoint"], device)
        pos = list(classifier.classes_).index(config["positive_class"])
        chunks = np.array_split(features, max(1, int(np.ceil(len(features) / 768))))
        print(f"Scoring with {config['n_estimators']} TabPFN ensemble members ...", flush=True)
        raw = np.concatenate([classifier.predict_proba(chunk)[:, pos] for chunk in chunks])
    clipped = np.clip(raw.astype(float), 1e-6, 1-1e-6)
    logits = np.log(clipped / (1-clipped)).reshape(-1, 1)
    calibrator = joblib.load(MODEL / "platt.joblib")
    return calibrator.predict_proba(logits)[:, list(calibrator.classes_).index(config["positive_class"])]


def predict(args):
    source = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    if "sequence" not in source or source.empty:
        raise ValueError("the input CSV must contain a sequence column and at least one peptide")
    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    pool = pd.concat([pd.read_csv(ROOT / config[key], dtype=str, keep_default_na=False)
                      for key in ("train_rows", "test_rows")], ignore_index=True)
    try:
        parsed = parse_input(source, pool)
    except FileNotFoundError as exc:
        raise FileNotFoundError("Missing encoder files. Install the release weights with setup_weights.py.") from exc
    entities = parsed.drop_duplicates("sample_id").set_index("sample_id", drop=False)
    reference = pd.read_csv(ROOT / "evaluation/reference_predictions.csv",
                            float_precision="round_trip").set_index("sample_id")
    known = entities.index[:0] if args.infer_all else entities.index.intersection(reference.index, sort=False)
    saved = reference.loc[known, ["role", "probability", "threshold"]].rename(columns={"role": "application"})
    novel = entities.loc[~entities.index.isin(known)]
    if not novel.empty:
        fresh = pd.DataFrame({"probability": score_new(novel, args.device, config),
                              "threshold": config["threshold"], "application": "production_refit"}, index=novel.index)
        saved = pd.concat([saved, fresh])
    if args.threshold in ("fixed", "0.53"):
        saved["threshold"] = 0.5 if args.threshold == "fixed" else 0.53
    saved["prediction"] = saved.probability.ge(saved.threshold).astype(int)
    # Assignment by row preserves duplicate inputs, input order and unrelated user metadata.
    result = source.copy()
    result["sample_id"] = parsed.sample_id
    for col in ("probability", "threshold", "prediction", "application"):
        result[col] = result["sample_id"].map(saved[col])
    result["version"] = config["name"] + " " + config["version"]
    result["threshold_mode"] = "fixed_053" if args.threshold == "0.53" else args.threshold
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.name + "." + uuid4().hex + ".tmp")
    try:
        result.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{len(result)} row(s), {len(known)} reference and {len(novel)} recomputed unique peptide(s). {args.output}")
