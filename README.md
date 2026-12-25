# Umami-MRNN2.0: PepFusion-PFN for umami peptide prediction from sequence and chemical structure

PepFusion-PFN takes a peptide sequence and estimates the probability that it belongs to the umami class. The name describes the predictor: **Pep** stands for peptide, **Fusion** refers to combining sequence and chemical representations, and **PFN** identifies the TabPFN classifier. The Umami-MRNN series began with an RNN–MLP model. This release retains the series name and introduces a different classification architecture. [中文使用与模型解读](README.zh-CN.md) · [Umami-MRNN 1.0 paper](https://doi.org/10.1016/j.foodchem.2022.134935)

## Run a prediction

1. Download this repository (Code → Download ZIP) and unzip it, or clone it. Open a terminal in the repository root. Use Python 3.12 and a fresh environment.

   ```bash
   python -m venv .venv
   ```

   Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux. The training environment used PyTorch 2.10.0 with CUDA 12.8 and BF16. With a compatible NVIDIA GPU, install the matching PyTorch build first. For CPU inference, install the CPU build instead. [PyTorch installation and previous builds](https://pytorch.org/get-started/previous-versions/)

   ```bash
   # NVIDIA CUDA 12.8
   python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
   # Then install the release dependencies
   python -m pip install -r requirements.txt
   ```

   On CPU, the first command is `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`. CPU inference runs the same 64-member fit and can take considerably longer.

2. Install the four weight archives from the **v2.0.1** GitHub Release. After a git clone, the installer finds the repository from `origin`.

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

The reference table gives `EPRHT` a probability of 0.975159 and class 1 at the 0.515 threshold. The new example `AQEVDG` has no experimental taste label in this release. Scores may vary slightly by device.

## Input and output

Supply a UTF-8 CSV with a `sequence` column containing standard one-letter amino acid codes. Whitespace is removed and lowercase is accepted. By default the predictor constructs a linear L-peptide with free termini. Optional `modification` accepts `N-acetyl`, `C-amide`, or both separated by a semicolon. Optional `smiles` (or `canonical_smiles`) must describe the same complete molecule and stereochemistry as the sequence plus declared modifications. Inputs exceeding encoder coverage produce an error. Both released splits contain unmodified peptides.

| Output column | Interpretation |
| --- | --- |
| `sample_id` | Reference entity ID, or a stable ID derived from the query sequence and chemical structure |
| `probability` | Platt-calibrated estimate of membership in the umami-positive class, on a 0–1 scale |
| `threshold`, `prediction` | Positive prediction (`1`) when probability ≥ threshold, negative (`0`) otherwise |
| `application` | `training_oof` for a stored out-of-fold training score, `independent_test` for a stored score for the independent test set, `production_refit` for a fresh full-fit prediction |
| `version`, `threshold_mode` | Predictor version and selected threshold policy |

The default uses the published fold threshold for a recognized training entity and 0.515 for recognized peptides in the independent test set and new peptides. A recognized entity must match both sequence and chemical structure. `--infer-all` runs the full fitted classifier even for recognized entities. Its outputs on training peptides are in-sample scores. `--threshold fixed` applies 0.50 to all rows. Use `--threshold 0.53` to reproduce the fixed 0.53 test comparison. Input order, repeated peptides, and user-supplied metadata such as an experiment ID are retained. A score estimates a binary label. Sensory intensity, perceived taste at a given concentration and receptor binding are separate measurements.

## Data

| File | Role | Entities | Umami (1) | Negative (0) | Length (residues) |
| --- | --- | ---: | ---: | ---: | ---: |
| [UmamiPep-Train2671](data/UmamiPep-Train2671.csv) | Development and final fitting (80%) | 2,671 | 1,513 | 1,158 | 2–39 |
| [UmamiPep-Test668](data/UmamiPep-Test668.csv) | Independent test set (20%) | 668 | 380 | 288 | 2–20 |

Each row represents one peptide entity. The training set and the independent test set share no entity IDs, amino acid sequences or sequence groups. `sample_id` identifies the entity, `sequence_group_id` identifies the sequence group used for splitting, `length` counts residues, and `label` stores the binary annotation. `modification` is blank for unmodified peptides. `canonical_smiles` stores the canonical isomeric structure. `clm_input_smiles` stores a tokenizer-compatible spelling of the same molecule. The `development_fold` column of the reference scores maps each training entity to its held-out fold (0–4). [Reference scores](evaluation/reference_predictions.csv)

## Model and evaluation

ESM-2 (650M) encodes the amino acid sequence and PeptideCLM-2 Hybrid Large encodes the corresponding molecule as SMILES. The predictor combines 64 selected physicochemical and sequence descriptors, 32 principal components from each encoder, and 42 features describing the first and last three residues (including position-validity masks). TabPFN-3.5 receives these 170 features. The final Platt calibrator was fitted on the logits of out-of-fold training probabilities. [Feature order](model/feature_order.csv) · [Model settings](model/config.json)

For each of the five outer folds, we fitted the feature transforms and TabPFN classifier on the other four folds. We used cross-fitted scores within those four folds to fit the Platt calibrator and select both the threshold rule and its cutoff for the held-out fold. Each of the 2,671 training peptides contributed one held-out prediction to the pooled results. The thresholds for folds 0–4 were 0.50, 0.59, 0.52, 0.50 and 0.50.

For the 668 peptides in the independent test set, raw probabilities were obtained by averaging predictions from 64 TabPFN ensemble members and subsequently calibrated using the fitted Platt calibrator. For deployment, we compared the three rules across the same five training folds. Applying one rule throughout gave pooled OOF accuracies of 91.54% (fixed), 91.50% (grid-optimized) and 91.54% (shrunk), with grid and shrunk cutoffs determined separately for each fold. The shrunk rule matched the fixed rule in accuracy and had a higher MCC (0.8283 versus 0.8278). Averaging the pooled OOF grid optimum of 0.53 with 0.50 gave the deployment threshold of 0.515.

| Evaluation | Decision rule | AUROC | Accuracy | MCC | False positives | False negatives |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training, five-fold out-of-fold | Fold-specific rule and cutoff | 0.9714 | 91.46% | 0.8266 | 105 | 123 |
| Independent test set | 0.515 | 0.9700 | 91.17% | 0.8207 | 26 | 33 |

The dataset was randomly divided into training and independent test sets at an 80:20 ratio using joint stratification by the umami labels available at the time of splitting and peptide length (seed 941). Following verification of the experimental labels, peptide assignments to the two sets remained unchanged. The independent test set was not used for partition selection, preprocessing, model fitting, probability calibration, or threshold selection. Five-fold cross-validation was performed exclusively on the training set (seed 20261113). [All thresholds and fold metrics](evaluation/metrics.csv)

## Third-party models

The release contains the team's frozen peptide classifier, fitted feature transform and Platt calibrator, plus three pretrained checkpoints. The distributed TabPFN-3.5 weights and derived predictor are subject to Prior Labs' non-commercial, non-production terms. The two encoders carry their respective MIT licenses. The archives include the original licensing notices. [Distribution notice](NOTICE.txt) · [TabPFN-3.5 license](licenses/TabPFN-3.5.txt) · [ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) · [PeptideCLM-2 checkpoint](https://huggingface.co/aaronfeller/peptideclm-2-hybrid-large/tree/8493202a315dd717d9b8c7291d44ce3a47a65fc5) · [TabPFN-3.5 checkpoint](https://huggingface.co/Prior-Labs/tabpfn_3_5/tree/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e)
