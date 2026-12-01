# Umami-MRNN2.0: PepFusion-PFN for umami peptide prediction from sequence and chemical structure

PepFusion-PFN takes a peptide sequence and estimates the probability that it belongs to the umami class. The name describes the predictor: **Pep** stands for peptide, **Fusion** refers to combining sequence and chemical representations, and **PFN** identifies the TabPFN classifier. The Umami-MRNN series began with an RNN–MLP model. This release retains the series name and introduces a different classification architecture. [中文使用与模型解读](README.zh-CN.md) · [Umami-MRNN 1.0 paper](https://doi.org/10.1016/j.foodchem.2022.134935)

## Run a prediction

1. Download this repository (Code → Download ZIP) and unzip it, or clone it. Open a terminal in the repository root. Use Python 3.12 and a fresh environment.

   ```bash
   python -m venv .venv
   ```

   Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux. The original run used PyTorch 2.10.0 with CUDA 12.8 and BF16. With a compatible NVIDIA GPU, install the matching PyTorch build first. For CPU inference, install the CPU build instead. [PyTorch installation and previous builds](https://pytorch.org/get-started/previous-versions/)

   ```bash
   # NVIDIA CUDA 12.8
   python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
   # Then install the release dependencies
   python -m pip install -r requirements.txt
   ```

   On CPU, the first command is `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`. CPU inference runs the same 64-member fit and can take considerably longer.

2. Install the four weight archives from the **v2.0.0** GitHub Release. After a git clone, the installer finds the repository from `origin`.

   ```bash
   python setup_weights.py
   ```

   After downloading the source ZIP, use `python setup_weights.py --repo OWNER/REPOSITORY`, replacing `OWNER/REPOSITORY` with the repository shown in your browser. For offline installation, download all four `pepfusion-*-v2.0.0.zip` files from the Release into one folder, keep them zipped, and run the following command. The installer checks SHA-256 for the archives and installed files.

   ```bash
   python setup_weights.py --assets-dir "path/to/downloads"
   ```

3. Run the included example, then substitute a CSV of your own. The example peptide is absent from both released splits and exercises the encoders, fitted classifier and calibrator. A second example with two reference records is available in `examples/reference_peptides.csv`.

   ```bash
   python predict.py --input examples/new_peptides.csv --output predictions.csv
   ```

   `--device auto` (default) selects CUDA when available and otherwise CPU. Use `--device cpu` or `--device cuda` to choose explicitly. Installed assets can be checked with `python setup_weights.py --verify-only`.

In a Windows CPU check with the release ZIPs installed offline, the full predictor returned 0.976735 for the new example `AQEVDG` (class 1). The same run recomputed 0.954844 for the test peptide `EPRHT`; its published reference is 0.955425 (also class 1). Small numerical differences can arise across inference devices. The example is a software check and has no experimental taste label in this release.

## Input and output

Supply a UTF-8 CSV with a `sequence` column containing standard one-letter amino acid codes. Whitespace is removed and lowercase is accepted. By default the predictor constructs a linear L-peptide with free termini. Optional `modification` accepts `N-acetyl`, `C-amide`, or both separated by a semicolon. Optional `smiles` (or `canonical_smiles`) must describe the same complete molecule and stereochemistry as the sequence plus declared modifications. Inputs exceeding encoder coverage produce an error. Both released splits contain unmodified peptides.

| Output column | Interpretation |
| --- | --- |
| `sample_id` | Reference entity ID, or a stable ID derived from the query sequence and chemical structure |
| `probability` | Platt-calibrated estimate of membership in the umami-positive class, on a 0–1 scale |
| `threshold`, `prediction` | Positive prediction (`1`) when probability ≥ threshold, negative (`0`) otherwise |
| `application` | `training_oof` for a stored out-of-fold training score, `independent_test` for a stored fixed-test score, `production_refit` for a fresh full-fit prediction |
| `version`, `threshold_mode` | Predictor version and selected threshold policy |

The default uses the published fold threshold for a recognized training entity and 0.53 for recognized test entities and new peptides. A recognized entity must match both sequence and chemical structure. `--infer-all` runs the full fitted classifier even for recognized entities. Its outputs on training peptides are in-sample scores. `--threshold fixed` applies 0.50. Input order, repeated peptides, and user-supplied metadata such as an experiment ID are retained. A score estimates a binary label. Sensory intensity, perceived taste at a given concentration and receptor binding are separate measurements.

## Data

| File | Role | Entities | Umami (1) | Negative (0) | Length (residues) |
| --- | --- | ---: | ---: | ---: | ---: |
| [UmamiPep-Train2671](data/UmamiPep-Train2671.csv) | Development and final fitting (80%) | 2,671 | 1,517 | 1,154 | 2–39 |
| [UmamiPep-Test668](data/UmamiPep-Test668.csv) | Fixed test split (20%) | 668 | 379 | 289 | 2–20 |

Each row represents a labeled peptide entity. The two files preserve the contents and row order of the development team's frozen splits. They have disjoint entity IDs, amino acid sequences and sequence groups. `sample_id` identifies the entity, `sequence_group_id` identifies the sequence group used for splitting, `length` counts residues, and `label` stores the binary annotation. `modification` is blank for unmodified peptides. `canonical_smiles` stores the canonical isomeric structure. `clm_input_smiles` stores a tokenizer-compatible spelling of the same molecule. The `development_fold` column of the reference scores maps each training entity to its held-out fold (0–4). [Reference scores](evaluation/reference_predictions.csv)

## Model and evaluation

ESM-2 (650M) encodes the amino acid sequence and PeptideCLM-2 Hybrid Large encodes the corresponding molecule as SMILES. The predictor combines 64 selected physicochemical and sequence descriptors, 32 principal components from each encoder, and 42 features describing the first and last three residues (including position-validity masks). TabPFN-3.5 receives these 170 features. The final Platt calibrator was fitted on the logits of out-of-fold training probabilities. [Feature order](model/feature_order.csv) · [Model settings](model/config.json)

| Evaluation | Decision rule | AUROC | Accuracy | MCC | False positives | False negatives |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training, five-fold out-of-fold | Fold-specific thresholds | 0.9390 | 86.41% | 0.7229 | 184 | 179 |
| Fixed test split | 0.53 | 0.9309 | 84.43% | 0.6824 | 54 | 50 |

The test entities were held out of feature-transform fitting, classifier fitting, calibration and threshold fitting. The team compared five candidate partitions and two workflows and consulted test-side results when selecting the released split. Interpret these figures as performance on the selected fixed split. Validation on an independently collected cohort would address generalization beyond this selection. [All thresholds and fold metrics](evaluation/metrics.csv)

## Third-party models

The release contains the team's frozen peptide classifier, fitted feature transform and Platt calibrator, plus three pretrained checkpoints. The distributed TabPFN-3.5 weights and derived predictor are subject to Prior Labs' non-commercial, non-production terms. The two encoders carry their respective MIT licenses. The archives include the original licensing notices. [Distribution notice](NOTICE.txt) · [TabPFN-3.5 license](licenses/TabPFN-3.5.txt) · [ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) · [PeptideCLM-2 checkpoint](https://huggingface.co/aaronfeller/peptideclm-2-hybrid-large/tree/8493202a315dd717d9b8c7291d44ce3a47a65fc5) · [TabPFN-3.5 checkpoint](https://huggingface.co/Prior-Labs/tabpfn_3_5/tree/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e)
