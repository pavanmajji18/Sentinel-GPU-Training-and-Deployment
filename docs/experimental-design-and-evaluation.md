# Project SENTINEL — Experimental Design, Training Results & Model Decision Report

**Execution Date:** `2026-12-06` · **Hardware:** Hyperstack NVIDIA RTX A4000 (`16 GB VRAM`) · **Dataset:** Supabase `sentinel-data/training/sft/*`

---

## 1. Experimental Design & Leakage Prevention

Project SENTINEL evaluates whether parameter-efficient fine-tuning of a compact LLM (**Qwen2.5-0.5B-Instruct**) with **LoRA** or **4-bit NF4 QLoRA** outperforms an apples-to-apples **XGBoost** tabular baseline on rare-event payment fraud detection while meeting strict latency and precision/recall operating gates.

### Chronological Data Splits & Class Prevalence

| Split | Period | Rows | Fraud Rows | Prevalence | Role in Protocol |
|---|---|---:|---:|---:|---|
| `train` | Jan–Oct 2025 | 72,050 | 438 | 0.61% | Model optimization (`4,818` balanced 10:1 rows for LLM; full `72,050` rows for XGBoost) |
| `validation` | Nov–Dec 2025 | 14,061 | 89 | 0.63% | XGBoost early stopping, Platt calibration (`a, b`), and `REVIEW` / `BLOCK` threshold selection |
| `holdout` | Jan–Feb 2026 | 13,889 | 73 | 0.53% | **Untouched acceptance split** evaluated strictly with frozen validation calibration & thresholds |

### Controlled Variables & Feature Parity

1. **Identical Transaction-Time Context (`fmt-v1`):** Both the LLMs (`sentinel/train.py`) and XGBoost (`xgboost_benchmark/features.py`) consume only fields serialized in the point-in-time `fmt-v1` prompt (`[TXN]`, `[CUST]`, `[CTX]`, `[HIST]`, `[TASK]`), extracting 25 numeric + 3 categorical features (`mcc`, `channel`, `weekday`) for XGBoost so neither family receives extra post-transaction features.
2. **Multi-Task Sequence Classification Head (`sentinel/model.py`):** Rather than slow autoregressive token generation, `Qwen2.5-0.5B-Instruct` is loaded via `AutoModelForSequenceClassification` with `NUM_LABELS = 9`:
   - `logit[0]`: Fraud logit trained with BCEWithLogits (`pos_weight = 1.0`).
   - `logit[1..8]`: Independent multi-label logits for `R01_NEW_DEVICE` through `R08_HIGH_RISK_MCC`, weighted at `reason_weight = 0.5`.
3. **Training Configuration Matrix:**

| Setting | LoRA (`20261206-033349-lora-hyperstack`) | QLoRA (`20261206-035610-qlora-hyperstack`) | XGBoost GPU (`xgb`) | XGBoost CPU (Repo Baseline) |
|---|---|---|---|---|
| **Base / Engine** | `Qwen/Qwen2.5-0.5B-Instruct` (`bf16`) | `Qwen/Qwen2.5-0.5B-Instruct` (`nf4` 4-bit + double quant, `bf16` compute) | `xgboost 3.4.1` (`hist`, `cuda`) | `xgboost 3.4.1` (`hist`, `cpu`) |
| **Adapter / Tree Config** | PEFT `SEQ_CLS`, `all-linear`, `r=16`, `alpha=32`, `dropout=0.05`, `modules_to_save=["score"]` | Identical PEFT config (`8,806,272` / `502,847,104` = **1.7513%** trainable) | `max_depth=5`, `eta=0.03`, `subsample=0.8`, `colsample=0.8`, `min_child_weight=5`, `lambda=1.0` | Identical tree hyperparameters |
| **Imbalance Handling** | Downsampled `10:1` (`4,818` rows: `438` fraud + `4,380` genuine) | Downsampled `10:1` (`4,818` rows: `438` fraud + `4,380` genuine) | Full `72,050` rows, `scale_pos_weight = sqrt(neg/pos) = 12.787` | Full `72,050` rows, `scale_pos_weight = 12.787` |
| **Optimization** | `adamw_torch`, lr `2e-4` cosine, 2 epochs (`604` steps), grad ckpt ON | `paged_adamw_8bit`, lr `2e-4` cosine, 2 epochs (`604` steps), grad ckpt ON | `best_iteration = 1,348` (early stop `200`) | `best_iteration = 1,154` (early stop `200`) |
| **Inference Serving** | Adapters merged (`merge_and_unload()`), `bf16` | Unmerged 4-bit NF4 base + PEFT adapters | Native CUDA Booster + `pred_contribs` SHAP | Native CPU Booster + `pred_contribs` SHAP |

---

## 2. Training Execution & Evaluation Metrics

### Training Footprint (Hyperstack NVIDIA RTX A4000)

| Model | Run Identifier | Train Runtime | Final Train Loss | Peak GPU VRAM | Validation Calibration (`a`, `b`) | Frozen Thresholds (`REVIEW` / `BLOCK`) |
|---|---|---:|---:|---:|---|---|
| **LoRA** | `20261206-033349-lora-hyperstack` | **870.7 s** (14.5 min) | `0.3166` | **2.4 GiB** | `a = 0.5586`, `b = -3.2349` | `0.0940` / `0.2935` |
| **QLoRA** | `20261206-035610-qlora-hyperstack` | **1,187.1 s** (19.8 min) | `0.3462` | **2.6 GiB** | `a = 0.5742`, `b = -3.2220` | `0.0728` / `0.2821` |
| **XGBoost (GPU)** | `xgb` (`Hyperstack GPU`) | **159.0 s** (2.6 min) | — | CUDA | `a = 0.6218`, `b = -1.1936` | `0.0563` / `0.6249` |
| **XGBoost (CPU)** | `xgboost_benchmark/artifacts` | **12.6 s** (`Local CPU Workstation`) | — | CPU | `a = 0.6481`, `b = -1.2506` | `0.0516` / `0.6017` |

### Validation Split (`14,061` rows, `89` fraud = `0.63%`)

| Model | PR-AUC | ROC-AUC | ECE (↓) | Recall@REVIEW | Precision@REVIEW | FPR@REVIEW (↓) | Flagged (REVIEW) | Precision@BLOCK | Flagged (BLOCK) | Reason Micro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (GPU)** | **0.2817** | **0.9874** | 0.002090 | 85.39% | 23.53% | 1.77% | 323 | **66.67%** | 6 | — |
| **XGBoost (CPU)** | 0.2797 | 0.9876 | 0.002000 | 85.39% | 21.78% | 1.95% | 349 | 71.43% | 7 | — |
| **Qwen LoRA** | 0.2368 | 0.9863 | 0.001207 | 85.39% | 21.53% | 1.98% | 353 | 32.26% | 31 | **0.9891** |
| **Qwen QLoRA** | 0.2392 | 0.9863 | **0.000632** | 85.39% | 20.38% | 2.13% | 373 | 31.15% | 61 | 0.9808 |

### Holdout Split — Frozen Acceptance Evaluation (`13,889` rows, `73` fraud = `0.53%`)

| Model | PR-AUC | ROC-AUC | ECE (↓) | Recall@REVIEW | Precision@REVIEW | FPR@REVIEW (↓) | Flagged (REVIEW) | Precision@BLOCK | Recall@BLOCK | Flagged (BLOCK) | Reason Micro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (GPU)** | **0.2169** | 0.9737 | 0.002058 | 80.82% | 18.21% | **1.92%** | 324 | 0.00% | 0.00% | 4 | — |
| **XGBoost (CPU)** | 0.2152 | 0.9730 | 0.001926 | **86.30%** | **18.31%** | 2.03% | 344 | **25.00%** | 1.37% | 4 | — |
| **Qwen LoRA** | 0.2016 | **0.9870** | **0.001037** | 84.93% | 18.13% | 2.03% | 342 | 22.22% | 8.22% | 27 | **0.9892** |
| **Qwen QLoRA** | 0.1826 | 0.9861 | 0.001138 | 84.93% | 16.80% | 2.22% | 369 | 14.29% | **9.59%** | 49 | 0.9810 |

### Reason-Code Per-Label F1 Breakdown (Holdout `13,889` rows)

| Reason Code | LoRA F1 | QLoRA F1 | Observation |
|---|---:|---:|---|
| `R01_NEW_DEVICE` | 0.9977 | 0.9954 | Near-exact feature grounding |
| `R02_GEO_MISMATCH` | 0.9995 | 0.9948 | Near-exact feature grounding |
| `R03_ODD_HOUR` | 0.9983 | 0.9955 | Near-exact feature grounding |
| `R04_FAILED_ATTEMPTS` | 0.9932 | 0.9704 | Strong detection; LoRA +0.023 higher |
| `R05_AMOUNT_SPIKE` | 0.6460 | 0.5787 | Moderate precision/recall on ratio thresholds |
| **`R06_NEW_ACCOUNT`** | **0.0000** | **0.0000** | **Blind spot:** zero positive F1 in both models (seen in `SCN_005`) |
| `R07_VELOCITY` | 0.9899 | 0.9520 | Strong velocity parsing |
| `R08_HIGH_RISK_MCC` | 0.9999 | 0.9996 | Near-exact category detection |
| **Micro-F1 (Overall)** | **0.9892** | **0.9810** | Strong structural extraction overall |

---

## 3. Live Inference Latency & Batch Benchmark (`<HYPERSTACK_VM_IP>`)

Measured via authenticated HTTP calls (`X-API-Key`) to the running Hyperstack endpoints (1 warmup + 10 single-transaction calls on `SCN_003`, plus a 200-row stratified holdout batch with `fraud_ratio=0.3`, `seed=1`, `60` fraud / `140` genuine):

| Metric | XGBoost (`:8001`, CUDA) | Qwen LoRA (`:8000`, merged bf16) | Qwen QLoRA (`:8002`, 4-bit NF4) |
|---|---:|---:|---:|
| **Server Latency p50 (single txn)** | **13.39 ms** | 25.03 ms | 77.52 ms |
| **Server Latency p99 (single txn)** | **13.78 ms** | 25.73 ms | 79.68 ms |
| **Client-to-VM RTT p50 (Remote Client -> Hyperstack)** | 373.02 ms | 369.55 ms | 477.08 ms |
| **200-Row Batch Total / Per-Txn** | 2,753.0 ms (**13.77 ms/txn**) | 5,172.2 ms (**25.86 ms/txn**) | 6,613.2 ms (**33.07 ms/txn**) |
| **200-Row Recall (REVIEW+BLOCK)** | 81.67% | 83.33% | **85.00%** |
| **200-Row Precision (REVIEW+BLOCK)** | 96.08% | 96.15% | **96.23%** |
| **200-Row Precision@BLOCK** | — (`0` blocked) | **100.0%** (`3` blocked) | **100.0%** (`4` blocked) |

*(Note: 200-row batch precision reflects the 30% enriched sample prevalence for comparative smoke testing, not the 0.53% production base rate. Decision agreement on the 200 rows: LoRA vs. XGBoost **93.0%**, QLoRA vs. XGBoost **92.5%**, LoRA vs. QLoRA **96.0%**.)*

---

## 4. Key Engineering Findings & Deployment Decision (`NO-GO` for Champion Replacement)

### Acceptance Checklist (`OBJ-01`–`OBJ-10` vs. GPU XGBoost Baseline)

| ID | Objective | Target | LoRA (Measured) | QLoRA (Measured) | Result |
|---|---|---|---|---|---|
| `OBJ-01` | Recall at REVIEW (holdout) | ≥ 85.0% | 84.93% (`62/73`) | 84.93% (`62/73`) | **FAIL** (marginal `-0.07%`) |
| `OBJ-02` | Precision at BLOCK (holdout) | ≥ 70.0% | 22.22% (`6/27`) | 14.29% (`7/49`) | **FAIL** |
| `OBJ-03` | Holdout PR-AUC | ≥ 0.80 | 0.2016 | 0.1826 | **FAIL** |
| `OBJ-04` | PR-AUC uplift vs. XGBoost | ≥ +0.03 | `-0.0153` (vs GPU) / `-0.0136` (vs CPU) | `-0.0342` (vs GPU) / `-0.0326` (vs CPU) | **FAIL** |
| `OBJ-05` | FPR@REVIEW vs. XGBoost | ≤ XGB + 0.5 pt | 2.03% vs 1.92% (`+0.11 pt`) | 2.22% vs 1.92% (`+0.30 pt`) | **PASS** |
| `OBJ-10` | Server scoring latency p99 | ≤ 250 ms | **25.73 ms** | **79.68 ms** | **PASS** |

### Why XGBoost Remains Champion (Scientific Analysis)

1. **ROC-AUC vs. PR-AUC Divergence Under 0.53% Prevalence:** Both LoRA (`0.9870`) and QLoRA (`0.9861`) achieved higher ROC-AUC and roughly half the calibration error (`ECE 0.0010–0.0011` vs `0.0021`) compared to XGBoost (`0.9737` ROC-AUC), yet trailed on PR-AUC (`0.2016` / `0.1826` vs `0.2169`). At 0.53% prevalence, average precision is governed heavily by top-score false positives, where tree splits on `fails_24h` (`32.6%` gain share) and `amt_ratio` (`27.6%` gain share) retained sharper extreme-tail precision on validation.
2. **Training Prior Shift (`10:1` Downsampling) vs. Full-Data Training:** The LLMs trained on `4,818` downsampled rows (`9.1%` fraud) while XGBoost saw all `72,050` rows (`0.61%` fraud). Additionally, `threshold_for_precision(0.70)` could not achieve 70% precision on validation for LoRA (max 32.26%) or QLoRA (31.15%), causing the fallback selector to pick unstable high-threshold points that degraded to 14–22% on holdout.
3. **QLoRA Memory & Latency Overhead on a 0.5B Model:** Counter-intuitively, QLoRA consumed **more** peak training VRAM (`2.6 GiB` vs `2.4 GiB`) and **36% longer** training time (`1,187.1s` vs `870.7s`) than LoRA because `prepare_model_for_kbit_training` upcasts LayerNorms/score head to FP32 and triggers per-step 4-bit NF4 dequantization overhead. At inference, merged `bf16` LoRA ran **3.1× faster** (`25.03 ms` p50 vs `77.52 ms` p50).
4. **`R06_NEW_ACCOUNT` Label Gap:** Zero F1 on `R06_NEW_ACCOUNT` across both LLMs caused missed signals on scenario `SCN_005` ("Brand-new account, large travel booking"), highlighting the need for dataset label auditing and feature-grounded reason gating before relying on LLM reason logits for automated decisions.

**Verdict:** **NO-GO** on promoting LoRA or QLoRA to replace XGBoost. **XGBoost remains the Production Champion** in the deployed AWS SQS pipeline (`CHAMPION=xgboost`), while **LoRA and QLoRA execute concurrently in Shadow Mode** to accumulate real-time comparison evidence.

---

## 5. Visual Training Proof (Hyperstack RTX A4000)

| LoRA Check & Completion (`train-sc1.png`) | QLoRA Start After LoRA (`train-sc2.png`) |
|---|---|
| ![LoRA training output](evidence/train-sc1.png) | ![QLoRA training start](evidence/train-sc2.png) |
| **QLoRA Completion (`train-sc3.png`)** | **QLoRA Validation & Holdout Start (`train-sc4.png`)** |
| ![QLoRA training completion](evidence/train-sc3.png) | ![QLoRA validation metrics](evidence/train-sc4.png) |
