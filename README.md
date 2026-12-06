# SENTINEL: Real-Time Payment Fraud Scoring & Champion/Challenger Streaming Platform

**GPU Models on Hyperstack (RTX A4000) → Amazon SQS / Kinesis Data Streams → Champion/Shadow Scorer (ECS Fargate) → Decision & Action → Streamlit Analytics & CloudWatch**

> **Verified Deployment Snapshot (`2026-12-06`):** Deployed in **AWS `ap-southeast-2` (Sydney)** using **Amazon SQS (`TF_VAR_stream_backend=sqs`)** for AWS Free Plan SCP compliance, scoring live traffic against **LoRA (`:8000`)**, **XGBoost GPU (`:8001`, Champion)**, and **QLoRA (`:8002`)** on Hyperstack (`<HYPERSTACK_VM_IP>`). See full evidence in [`docs/architecture-and-compliance.md`](docs/architecture-and-compliance.md), [`docs/experimental-design-and-evaluation.md`](docs/experimental-design-and-evaluation.md), and [`docs/execution-logs/`](docs/execution-logs/).

```
  Hyperstack GPU VM (RTX A4000)            AWS ap-southeast-2 / Sydney (Terraform IaC, VPC 10.40.0.0/16)
  ┌────────────────────────────┐          ┌──────────────────────────────────────────────────────────────────────┐
  │ LoRA    API :8000 (shadow) │          │ Event Bus (SQS or Kinesis)       ALB  /        → ui     :8501        │
  │ XGBoost API :8001 (champ)  │◀── HTTP ─┤  sentinel-prod-transactions          /live/*  → stream :8003        │
  │ QLoRA   API :8002 (shadow) │  + key   │  sentinel-prod-decisions         ECS Fargate: ONE task, 2 containers │
  │ hyperstack/pipeline.sh     │          │  (24h retention, SSE encrypted)  ECR · S3 · SSM · CloudWatch · SNS   │
  └────────────────────────────┘          └──────────────────────────────────────────────────────────────────────┘
  GitHub (main) ──▶ Actions: 4 pytest suites + terraform fmt/validate ──▶ OIDC Role (no AWS keys) ──▶ ECR + ECS
```

* **GPU model training and inference (`sentinel/`, `xgboost_benchmark/`, `hyperstack/`)**: Qwen2.5-0.5B-Instruct (LoRA & 4-bit NF4 QLoRA) and CUDA XGBoost are trained on the GPU VM and served behind `X-API-Key` authentication (`/score`, `/stats` authenticated; `/health` unauthenticated for health checks).
* **AWS streaming & control plane (`infra/`, `stream/`, `ui/`, `scripts/ops.py`)**: Application Load Balancer (HTTP `:80`, optional HTTPS via `certificate_arn`), Streamlit 8-tab evaluation & live-flow UI (`:8501`), FastAPI stream producer/scorer (`:8003`), S3 holdout replay dataset, SSM `SecureString` secrets, CloudWatch dashboard + 7 alarms, and SNS topics. When `TF_VAR_hyperstack_host` is unset, `infra/ecs.tf` falls back to running the pre-trained CPU `xgboost` container (`:8001`) inside the Fargate task.
* **Dual Event-Bus Backend (`stream_backend = "sqs" | "kinesis"`)**:
  * `sqs` (verified live in `ap-southeast-2`): Provisioned SSE-encrypted queues `sentinel-prod-transactions` and `sentinel-prod-decisions` (`24h` retention). `SqsReader` uses `auto_ack=False` and deletes messages only after SQLite WAL `INSERT OR IGNORE` persistence.
  * `kinesis` (`ap-south-1` default in IaC/`ops.py`, verified via `moto` unit tests in CI): Provisions 1-shard KMS-encrypted streams with `TRIM_HORIZON` replay rebuild on task restart. *(Note: UI copy in `ui/analytics.py` and `stream/sentinel_stream/flow.html` displays "Amazon Kinesis" labels regardless of backend.)*
* **On-demand traffic & fail-closed scoring**: Traffic flows only when started via the **Live Flow** tab (`POST /live/api/producer`) or when `AUTO_START=1`. `score_batch()` queries **XGBoost (champion)** and **LoRA / QLoRA (shadow)** concurrently in a thread pool. If all scoring endpoints are unreachable, scoring fails closed to `REVIEW` (`NoModel` CloudWatch alarm → SNS):
  * `ALLOW` → emits `action = "APPROVE"` to SQLite and the `decisions` bus.
  * `REVIEW` → emits `action = "STEP_UP_AUTH"` to SQLite and the `decisions` bus (external OTP/analyst-queue consumers are **Planned / Roadmap**).
  * `BLOCK` → emits `action = "BLOCK_AND_ALERT"` to SQLite, the `decisions` bus, and SNS topic `sentinel-<env>-fraud-actions` (automated card-freeze downstream subscribers are **Planned / Roadmap**).

---

## Proof of Work & Verified Execution Results (`2026-12-06`)

### 1. Model Training & Holdout Evaluation (Hyperstack NVIDIA RTX A4000)

Trained on Supabase `sentinel-data/training/sft/*` chronological splits (`train`: Jan–Oct 2025, `72,050` rows / `438` fraud; `validation`: Nov–Dec 2025, `14,061` rows / `89` fraud; `holdout`: Jan–Feb 2026, `13,889` rows / `73` fraud, `0.53%` prevalence). Platt calibration and `REVIEW` (`recall >= 0.85`) / `BLOCK` (`precision >= 0.70`) thresholds were fit strictly on `validation` and frozen before `holdout`.

| Model | Run ID | Train Time | Peak VRAM | Holdout PR-AUC | Holdout ROC-AUC | ECE (↓) | Recall @REVIEW | Prec @BLOCK | Reason F1 | Server p50 / p99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (GPU CUDA)** | `xgb` | 159.0 s | CUDA | **0.2169** | 0.9737 | 0.00206 | 80.82% | 0.00% (`4` flagged) | — | **13.39 / 13.78 ms** |
| **XGBoost (CPU Repo)** | `artifacts` | 12.6 s | CPU | 0.2152 | 0.9730 | 0.00193 | **86.30%** | **25.00%** (`4` flagged) | — | — |
| **Qwen2.5-0.5B LoRA** | `20261206-033349-lora-hyperstack` | 870.7 s | **2.4 GiB** | 0.2016 | **0.9870** | **0.00104** | 84.93% | 22.22% (`27` flagged) | **0.9892** | 25.03 / 25.73 ms |
| **Qwen2.5-0.5B QLoRA** | `20261206-035610-qlora-hyperstack` | 1,187.1 s | 2.6 GiB | 0.1826 | 0.9861 | 0.00114 | 84.93% | 14.29% (`49` flagged) | 0.9810 | 77.52 / 79.68 ms |

* **200-Row Holdout Batch Benchmark (`fraud_ratio=0.3`, `60` fraud / `140` genuine):** LoRA (`25.86 ms/txn`, Recall `83.33%`, Precision `96.15%`, Prec@BLOCK `100%`), QLoRA (`33.07 ms/txn`, Recall `85.00%`, Precision `96.23%`, Prec@BLOCK `100%`), XGBoost GPU (`13.77 ms/txn`, Recall `81.67%`, Precision `96.08%`).
* **Deployment Decision (`NO-GO` on Champion Replacement):** Both LoRA and QLoRA achieve superior ROC-AUC (`0.987` vs `0.974`), ~2x lower ECE, and `<80 ms` server p99 latency, but fall short of `OBJ-02` (`BLOCK` precision `>= 70%`), `OBJ-03` (`PR-AUC >= 0.80`), and `OBJ-04` (`+0.03` PR-AUC uplift over XGBoost). **XGBoost remains the Production Champion**, with **LoRA & QLoRA executing in concurrent Shadow Mode**.
* **Visual Proof:** [`docs/evidence/train-sc1.png`](docs/evidence/train-sc1.png) · [`train-sc2.png`](docs/evidence/train-sc2.png) · [`train-sc3.png`](docs/evidence/train-sc3.png) · [`train-sc4.png`](docs/evidence/train-sc4.png)

### 2. AWS SQS Streaming & Infrastructure Deployment (`ap-southeast-2`)

* **Terraform Provisioning:** `47` main-stack resources + `3` bootstrap IAM OIDC resources applied cleanly via `scripts/ops.py up` (`0` failures).
* **ECS Fargate Status:** Cluster `sentinel-prod`, Service `sentinel-prod-app` (`ACTIVE`, `1/1` running task, `sentinel-prod-app:2`, `FARGATE`), ALB `sentinel-prod-<alb-id>.ap-southeast-2.elb.amazonaws.com` (`/_stcore/health` `ok`, `/live/health` `{"status":"ok","stream":"connected"}`).
* **End-to-End SQS Pipeline Verification:** Injected a 10-event `account_takeover` ring burst + 32 `MixSource` (`s3://sentinel-prod-data-<AWS_ACCOUNT_ID>/data/sft/holdout` + synthetic) transactions (`42` total). All `42` were consumed from `sentinel-prod-transactions`, scored by all 3 Hyperstack models (`0` errors), persisted to SQLite WAL, published to `sentinel-prod-decisions` (`ApproximateNumberOfMessages=42`), and emitted to CloudWatch namespace `Sentinel/prod` with all `7` CloudWatch Alarms in state `OK`.
* **CI Verification:** GitHub Actions workflow [`47610781532`](https://github.com/pavanmajji18/Sentinel-GPU-Training-and-Deployment/actions/runs/47610781532) passed all 5 CI jobs (`stream`, `xgboost`, `ui`, `llm` excluding `@pytest.mark.smoke`, `terraform` fmt/validate). In that run, the `deploy` job was skipped prior to configuring `AWS_ROLE_ARN`; local test verification is recorded in [`docs/execution-logs/ci-and-unit-tests.txt`](docs/execution-logs/ci-and-unit-tests.txt) (note: `moto`-backed Kinesis/SQS tests and live `UI_TEST_*` tests skip when optional test dependencies/URLs are absent locally).

### 3. Detailed Documentation & Logs

* [Architecture, SQS/Kinesis Design & Compliance Controls](docs/architecture-and-compliance.md)
* [Experimental Design, Training Metrics & Decision Analysis](docs/experimental-design-and-evaluation.md)
* [Raw Sanitized Execution Logs & JSON Artifacts](docs/execution-logs/) (`aws-sqs-deployment-summary.txt`, `hyperstack-training-summary.json`, `live-inference-benchmark.json`, `aws-live-e2e-sqs-verification.json`, `aws-inventory.json`, `ci-and-unit-tests.txt`)

---

## AWS Isolation Guarantees

This stack is designed to deploy cleanly alongside existing workloads without colliding with shared AWS resources:

| Guarantee | How |
|---|---|
| Own network | New VPC `10.40.0.0/16`, dedicated public subnets, IGW, ALB, and security groups. No VPC peering or shared subnets. |
| Own names | Every resource is named `<project>-<environment>-*` (default `sentinel-prod-*`: ECS cluster, ALB, ECR `sentinel-prod/*`, IAM roles, log groups, SSM `/sentinel-prod/*`, buckets). |
| Own tags | Every resource is tagged `Project=sentinel`, `ManagedBy=terraform`. |
| Own state | Terraform state lives in `sentinel-tfstate-<account>-<region>`. `destroy` removes only resources tracked in that state. |
| Pre-flight check | `python scripts/ops.py check` (read-only) verifies that no existing resource uses these names, a VPC slot is free, and configured Hyperstack endpoints answer. `ops.py up` aborts if checks fail. |
| Clean teardown | `ops.py down` destroys the main stack (ECR images and buckets included). `ops.py audit` lists any remaining resources tagged `Project=sentinel`. |

Account-wide IAM items (global, not per-region):
* The role `sentinel-github-deploy` (created by `infra/bootstrap/main.tf` when `GITHUB_REPO` is set).
* The GitHub OIDC provider `token.actions.githubusercontent.com`, created only if the account has none and removed by `ops.py down --all` only if created by this project's bootstrap state.

The deploy role can be assumed only by GitHub Actions runs from the configured repository's `main` branch or `production` environment.

---

## Configuration Checklist

| # | Setting | Where it comes from | Goes into |
|---|---|---|---|
| 1 | `TF_VAR_hyperstack_host` | Public IP of the Hyperstack VM, written to `output/aws.env` by `pipeline.sh` (leave empty to use in-task CPU XGBoost) | `.env` locally |
| 2 | `TF_VAR_model_api_key` | Generated on the VM in `output/aws.env` (matches `SENTINEL_API_KEY` in the VM's `.env`) | `.env` locally |
| 3 | `SUPABASE_URL`, `SUPABASE_KEY` | Supabase project holding `sentinel-data/training/sft/*` (training/evaluation data) | `.env` on the **VM** (optional locally) |
| 4 | AWS credentials | `aws configure` or `aws login` | Local AWS CLI profile |
| 5 | *(optional)* GitHub CLI login | `gh auth login` (wires Actions variables and secrets during `ops.py up`) | Local `gh` CLI |
| 6 | *(optional)* `TF_VAR_alert_email` | Email for CloudWatch alarm SNS notifications | `.env` locally |
| 7 | *(optional)* `AWS_REGION` | Default `ap-south-1`. Use `ap-southeast-2` (or your home region) for AWS Free Plan SCP compliance | `.env` locally |
| 8 | *(optional)* `TF_VAR_stream_backend` | `kinesis` (default) or `sqs` (for accounts where Kinesis is SCP-blocked) | `.env` locally |

Terraform automatically provisions the Kinesis streams or SQS queues, `CONTROL_API_KEY`, SSM `SecureString` parameters, and GitHub OIDC role/variables (when `gh` is authenticated).

`.env` is git-ignored. Initialize from the template: `copy .env.example .env` (PowerShell) or `cp .env.example .env` (bash).

**Prerequisites:** Python 3.10+, Git, AWS CLI v2, Terraform ≥ 1.6 (`>= 1.10` recommended for S3 native state locking), Docker Desktop (running), and optionally GitHub CLI (`gh`).

---

## End-to-End Deployment Runbook

### Step 1: Provision the Hyperstack GPU VM
1. In Hyperstack, launch or restore a single-GPU NVIDIA VM (≥ 16 GB VRAM) using an Ubuntu image *with NVIDIA drivers/CUDA*, SSH key, and public IP.
2. Open inbound firewall rules for **TCP 22, 8000, 8001, 8002**. (ECS Fargate has no fixed egress IP; `X-API-Key` authenticates calls to the model ports.)
3. Record the **public IP** (it may change after hibernate/restore).

### Step 2: Train and Serve All Models on the GPU VM
```bash
ssh ubuntu@<VM_IP>
git clone https://github.com/pavanmajji18/Sentinel-GPU-Training-and-Deployment.git sentinel   # first time only
cd sentinel && git pull
cp -n .env.example .env && nano .env        # set SUPABASE_URL and SUPABASE_KEY
bash hyperstack/pipeline.sh                 # runs in tmux; safe to close SSH
tail -f output/pipeline.log                 # wait for "PIPELINE DONE"
cat output/aws.env                          # TF_VAR_hyperstack_host & TF_VAR_model_api_key
```
`pipeline.sh` executes six automated steps:
1. `setup_vm.sh`: `.venv`, CUDA PyTorch, Python requirements, SFT data download, Qwen2.5-0.5B-Instruct weights cache.
2. `check.sh`: environment and GPU health verification.
3. Train **LoRA** (`sentinel.train --tag hyperstack --method lora`).
4. Train **QLoRA** (`sentinel.train --tag hyperstack --method qlora`).
5. Train **XGBoost** (`xgboost_benchmark/train.py --device cuda --out output/xgb`).
6. Serve all three (`LoRA :8000`, `XGBoost :8001`, `QLoRA :8002`, auto-restarting in tmux) and write `output/aws.env`.

| Variant | Command |
|---|---|
| Full training (~20–30 min) | `bash hyperstack/pipeline.sh` |
| Short demo training (~5 min) | `QUICK=1 bash hyperstack/pipeline.sh` |
| VM restarted, models already trained, just serve | `SKIP_TRAIN=1 bash hyperstack/pipeline.sh` |
| Health check (GPU, data, runs, APIs) | `bash hyperstack/check.sh` |

### Step 3: Configure Local Environment (PowerShell, repo root)
```powershell
git pull
copy .env.example .env      # first time only; fill TF_VAR_hyperstack_host and TF_VAR_model_api_key
python scripts/ops.py check  # read-only; must end with "ready to deploy"
```

### Step 4: Provision & Deploy AWS Stack
```powershell
python scripts/ops.py up
```
This runs: `check` → `bootstrap` (state bucket, OIDC deploy role, GitHub Actions variables/secrets) → `ECR` creation → Docker build & push (`ui`, `stream`, `xgboost`) → S3 holdout dataset upload → `terraform apply` (VPC, ALB, ECS Fargate, SQS/Kinesis, CloudWatch, SNS) → ECS stability wait → URL summary.

Use `python scripts/ops.py status` at any time to display active URLs and service health.

### Step 5: Operate & Monitor
1. Open the printed **dashboard URL**, go to **Live Flow**, and click **Start auto traffic** (or **Inject attack** to fire a fraud-ring burst).
2. View the animated pipeline diagram at `<dashboard_url>/live/flow`.
3. Inspect the **Analytics** tab (risky devices, customers, merchants, IPs, fraud rings, MCC/channel/hour/city breakdowns, live model recall/precision/latency, and ECS task resource usage).
4. Monitor **CloudWatch** dashboard `sentinel-prod`, logs `/ecs/sentinel-prod/{ui,stream,xgboost}`, and SNS topic `sentinel-prod-alerts`.
5. Click **Stop** on Live Flow to stop traffic generation.

### Step 6: Automated CI/CD (`ci.yml`, `deploy.yml`, `destroy.yml`)
Pushing to `main` triggers `.github/workflows/deploy.yml` (via OIDC, with zero static AWS keys stored in GitHub):

| Workflow | Trigger | Behavior |
|---|---|---|
| `ci.yml` | Every PR / non-`main` push | Runs 4 pytest suites (`stream`, `xgboost`, `ui`, `llm` without smoke tests) + `terraform fmt` / `validate` |
| `deploy.yml` | Push to `main` (ignoring markdown/`docs/**`) or manual dispatch | Runs `ci.yml`, assumes `AWS_ROLE_ARN` via OIDC, runs `python scripts/ops.py deploy --tag <sha>` |
| `destroy.yml` | Manual dispatch (confirm `<project>-<environment>`, e.g. `sentinel-prod`) | Runs `python scripts/ops.py down -y` |

### Step 7: Recovering After VM Restart / IP Change
```bash
# On Hyperstack VM
cd sentinel && SKIP_TRAIN=1 bash hyperstack/pipeline.sh && tail -f output/pipeline.log
```
```powershell
# Locally: update TF_VAR_hyperstack_host in .env, then
python scripts/ops.py deploy      # or: gh variable set HYPERSTACK_HOST --body <new_ip>, then re-run deploy.yml
```

### Step 8: Teardown (Stop All Cloud Costs)
```powershell
python scripts/ops.py down        # type sentinel-prod; destroys only resources in this stack's state
python scripts/ops.py audit       # confirms nothing tagged Project=sentinel remains
python scripts/ops.py down --all  # also destroys the Terraform state bucket and CI deploy role
```
On the Hyperstack VM, run `tmux kill-server` and **hibernate or terminate the VM** in the Hyperstack console.

---

## Data, Storage & Cost Notes

| Component | Resource | Purpose |
|---|---|---|
| Event Bus (SQS or Kinesis) | `sentinel-prod-transactions`, `sentinel-prod-decisions` (24h retention) | Transports incoming transactions and scored decisions/actions. |
| SQLite WAL (`stream` container) | `/data/sentinel.db` | Fast local analytics queries. On `kinesis`, rebuilt via `TRIM_HORIZON` replay on task restart; on `sqs`, `Processor.rebuild()` is a no-op because acknowledged messages are deleted. |
| S3 Bucket | `sentinel-prod-data-<account>` | Holds `holdout/*.jsonl.gz` replayed by `MixSource` alongside synthetic fraud rings. |
| SSM Parameter Store | `/sentinel-prod/{model-api-key,control-key}` (`SecureString`) | Injected at ECS task startup; never baked into container images or git. |
| CloudWatch & SNS | Log groups, Container Insights, custom metrics, 7 alarms | System/app telemetry and alert notifications. |

**Estimated AWS baseline cost if left running (excluding Hyperstack GPU hourly billing):**
* Fargate (`1 vCPU / 2 GB`): ~$35/month
* Application Load Balancer: ~$18/month
* CloudWatch logs & metrics: a few $/month
* Kinesis (2 streams × 1 shard, when `stream_backend=kinesis`): ~$25/month (SQS free-tier/pay-per-request avoids fixed shard cost)

---

## Local Development & Standalone Services

### Option A: Full Local Pipeline via Docker Compose (No AWS Required)
```bash
docker compose up -d --build        # moto Kinesis emulator + stream (:8003) + XGBoost (:8001) + UI (:8501)
# Open http://localhost:8501 -> Live Flow -> Start auto traffic
# Optional GPU LLM service on a CUDA host:
# LLM_RUN=<run-dir> docker compose --profile gpu up -d --build llm
```

### Option B: Hyperstack GPU Models + Local Dashboard
1. **On the Hyperstack VM** (`ssh ubuntu@<VM_IP>`):
   ```bash
   cd sentinel && git pull
   bash hyperstack/setup_vm.sh                      # installs venv, CUDA torch, deps, data, Qwen weights
   bash hyperstack/check.sh --full                  # GPU forward pass + pytest
   bash hyperstack/train.sh                         # LoRA
   bash hyperstack/train.sh --method qlora          # 4-bit QLoRA
   bash hyperstack/xgb.sh train                     # CUDA XGBoost -> output/xgb
   PUBLIC_IP=<VM_IP> bash hyperstack/serve_all.sh   # serves LoRA :8000, XGBoost :8001, QLoRA :8002
   ```
2. **On your local machine** (PowerShell, from the repository root):
   ```powershell
   & ui\run_service.ps1 -VmIp <VM_IP> -Key <SENTINEL_API_KEY> -Rebuild
   # Or run Streamlit directly without Docker:
   # $env:LORA_URL="http://<VM_IP>:8000"; $env:QLORA_URL="http://<VM_IP>:8002"; $env:XGB_URL="http://<VM_IP>:8001"
   # $env:LLM_API_KEY="<key>"; $env:XGB_API_KEY="<key>"; streamlit run ui/app.py
   ```
3. **Standalone XGBoost API** (`xgboost_benchmark/` includes pre-trained CPU artifacts in `xgboost_benchmark/artifacts/`):
   ```powershell
   powershell -ExecutionPolicy Bypass -File xgboost_benchmark\run_service.ps1   # Linux/macOS: bash xgboost_benchmark/run_service.sh
   ```

All three scoring services expose the same `/score` JSON contract (`POST /score` returning `{transaction_id, fraud_probability, decision, confidence, reason_codes, explanation}`) and `GET /stats` / `GET /health`. The Streamlit UI (`ui/app.py`) provides 8 tabs: **Overview**, **Live Flow**, **Analytics**, **LoRA vs QLoRA**, **Benchmark**, **Live Test**, **Batch Test**, and **Decision**.

### Repository Structure
| Path | Purpose |
|---|---|
| `sentinel/` | Qwen2.5-0.5B-Instruct LoRA/QLoRA training, Platt calibration, evaluation, and HTTP inference server |
| `xgboost_benchmark/` | Point-in-time `fmt-v1` feature parser, XGBoost training, pre-trained artifacts, and FastAPI service |
| `stream/` | Event bus abstraction (SQS + Kinesis), synthetic/dataset producer, concurrent scorer, SQLite store, live flow UI |
| `ui/` | 8-tab Streamlit analytics, evaluation, live test, batch benchmark, and Go/No-Go decision dashboard |
| `hyperstack/` | Automated VM setup, health checks, tmux training/serving wrappers |
| `infra/` | Terraform IaC (`infra/bootstrap/` for OIDC + state bucket; `infra/` for VPC, ALB, ECS, SQS/Kinesis, CloudWatch, SNS) |
| `scripts/ops.py` | End-to-end deployment, pre-flight isolation check, dataset seeding, status, audit, and teardown CLI |
| `tests/`, `stream/tests/`, `ui/tests/`, `xgboost_benchmark/tests/` | Unit and integration test suites |

---

## Operational Readiness Checklist & Troubleshooting

### Pre-Run Verification Checklist
1. Verify local/cloud services: `docker ps` (local) or `python scripts/ops.py status` (AWS).
2. On the GPU VM, verify environment readiness: `bash hyperstack/check.sh --full` reports `ALL GOOD`.
3. Verify model APIs respond with `status: "ok"` on ports `8000`, `8001`, and `8002` (`curl http://<VM_IP>:8001/health`).
4. Open the dashboard (`http://localhost:8501` locally or the ALB URL on AWS) and confirm all active model status indicators are online.

> **Security Note:** Plain HTTP with shared `X-API-Key` headers is intended for development and showcase validation. Before processing sensitive production traffic, configure ACM HTTPS (`certificate_arn`) on the ALB and terminate TLS/PrivateLink in front of model inference endpoints.

| Symptom | Fix |
|---|---|
| `check`: WARN Hyperstack not reachable | Confirm `pipeline.sh` finished, firewall allows TCP `8000–8002`, and `TF_VAR_hyperstack_host` matches the current VM IP. |
| `check`: FAIL VPC quota | Target region hit its VPC quota; clean up unused VPCs or request a quota increase. |
| `check`: FAIL names already exist | A previous deployment was orphaned. Run `python scripts/ops.py audit`, clean up `sentinel-prod` resources, or set `ENVIRONMENT=prod2` in `.env`. |
| Dashboard shows models offline / every decision is `REVIEW` | Hyperstack VM IP changed (see Step 7), `tmux` server stopped, or `.env` API key mismatches `output/aws.env`. |
| `deploy.yml` deploy job skipped | Run `python scripts/ops.py up` first so `AWS_ROLE_ARN` and repository variables/secrets are configured. |
| `setup_vm.sh`: `cuda False` | VM image driver is too old for default `cu126`; pick a newer CUDA image or override `TORCH_INDEX`. |
| CUDA OOM while training | Gradient checkpointing is enabled by default (~2.4–2.6 GiB peak VRAM). Reduce further with `--batch-size 8 --grad-accum 2`. |
| `train.sh` says a run is in progress | Follow `tail -f output/last_train.log`, or pass `FORCE=1 bash hyperstack/train.sh ...` to replace it. |

---

## Planned / Roadmap

The following capabilities represent the target enterprise production architecture beyond the currently verified showcase implementation:

* **Downstream Action Consumers (Planned / Roadmap):** Integrate external subscribers on `sentinel-<env>-decisions` and SNS `sentinel-<env>-fraud-actions` for automated OTP step-up delivery (`STEP_UP_AUTH`), analyst case-management queues, and idempotent card-issuer freeze workflows (`BLOCK_AND_ALERT`).
* **Asynchronous Decoupled Shadow Scoring (Planned / Roadmap):** Decouple shadow LoRA/QLoRA execution from the synchronous `ThreadPoolExecutor` batch join in `score_batch()` so slow challenger inference never impacts champion latency SLAs.
* **Private GPU Hosting & End-to-End TLS (Planned / Roadmap):** Migrate external HTTP GPU endpoints (`<HYPERSTACK_VM_IP>:8000–8002`) into private AWS SageMaker or Multi-AZ EKS GPU pools behind VPC endpoints/PrivateLink, and enforce ACM HTTPS (`certificate_arn`) on the ALB.
* **Online Feature Store & Durable Event Lake (Planned / Roadmap):** Replace prebuilt `fmt-v1` replay prompts and single-task ephemeral SQLite WAL with a point-in-time online feature store (e.g., ElastiCache Redis), Aurora PostgreSQL / DynamoDB persistence, and multi-task horizontal scaling.
* **Live Multi-Shard Kinesis / MSK Verification (Planned / Roadmap):** Deploy and benchmark `stream_backend = "kinesis"` (or Amazon MSK) with dead-letter queues and immutable S3 Firehose archiving outside AWS Free Plan SCP constraints.
* **Explanation Alignment & Grounding Gate (Planned / Roadmap):** Extend LLM training beyond multi-task sequence classification with CPT → SFT → DPO alignment and a factual-grounding gate addressing the `R06_NEW_ACCOUNT` blind spot.
* **Full CI/CD Live Deployment & In-Task Fallback Verification (Planned / Roadmap):** Execute an end-to-end push-triggered `deploy.yml` rollout using the bootstrapped OIDC role and benchmark the CPU in-task XGBoost Fargate fallback mode (`TF_VAR_hyperstack_host=""`).

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
