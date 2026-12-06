# Project SENTINEL — System Architecture, Streaming Design & Compliance Controls

**Deployment Snapshot:** `2026-12-06` · **AWS Region:** `ap-southeast-2` (Sydney) · **Event Bus:** Amazon SQS (`TF_VAR_stream_backend=sqs`) · **GPU Host:** Hyperstack NVIDIA RTX A4000 (`<HYPERSTACK_VM_IP>`)

---

## 1. End-to-End Architecture

Project SENTINEL separates **compute-intensive GPU model training and inference** (hosted on a dedicated Hyperstack NVIDIA RTX A4000 VM) from **event-driven stream ingestion, champion/challenger orchestration, analytics, and observability** (provisioned via Terraform in an isolated AWS VPC).

```mermaid
flowchart LR
    subgraph Data["Data & Model Lineage"]
        SB["Supabase Storage (sentinel-data)"] -->|"SFT splits: train/val/holdout"| VM["Hyperstack GPU VM (RTX A4000)"]
        SB -->|"ops.py dataset / seed_dataset"| S3["S3 Bucket (AES256, Private)"]
    end

    subgraph GPU["Hyperstack GPU Inference Services"]
        LORA["LoRA API :8000 (Qwen2.5-0.5B bf16 merged)"]
        XGB["XGBoost API :8001 (CUDA hist depth=5)"]
        QLORA["QLoRA API :8002 (Qwen2.5-0.5B 4-bit NF4)"]
    end

    subgraph AWS["AWS ap-southeast-2 (Isolated VPC 10.40.0.0/16)"]
        ALB["Application Load Balancer"] -->|"/"| UI["Streamlit UI :8501 (ECS Fargate)"]
        ALB -->|"/live/*"| API["Stream Service :8003 (ECS Fargate)"]
        API -->|"MixSource (S3 + Synthetic)"| SQS_TX["SQS: sentinel-prod-transactions (SSE)"]
        SQS_TX -->|"Long-poll batch <=10"| PROC["Processor Thread (Champion/Shadow)"]
        PROC -->|"POST /score + X-API-Key"| XGB
        PROC -->|"Shadow POST /score"| LORA
        PROC -->|"Shadow POST /score"| QLORA
        PROC -->|"INSERT OR IGNORE"| SQLITE[("SQLite WAL Store")]
        PROC -->|"Scored Decision + Action"| SQS_DEC["SQS: sentinel-prod-decisions (SSE)"]
        PROC -->|"BLOCK_AND_ALERT"| SNS_ACT["SNS: sentinel-prod-fraud-actions"]
        PROC -->|"60s Custom Metrics"| CW["CloudWatch Dashboard & 7 Alarms"]
        CW -->|"Breach Notification"| SNS_ALT["SNS: sentinel-prod-alerts"]
    end

    VM --> LORA
    VM --> XGB
    VM --> QLORA
    S3 --> API
```

### Deployed Component Inventory (`sentinel-prod`)

| Layer | Component | Implementation Details |
|---|---|---|
| **VPC & Networking** | `vpc-<redacted>` | Dedicated `10.40.0.0/16` VPC across `ap-southeast-2a` (`10.40.0.0/24`) & `ap-southeast-2b` (`10.40.1.0/24`), Internet Gateway, no VPC peering, no shared subnets. |
| **Ingress & Routing** | ALB `sentinel-prod` | HTTP `:80` listener with 300s idle timeout for Streamlit WebSockets; default `/` forwards to UI target group (`:8501`), priority-10 rule `/live` & `/live/*` forwards to Stream target group (`:8003`). |
| **Compute** | ECS Fargate `sentinel-prod-app` | Single task (`1024` CPU / `2048` MiB RAM, X86_64 Linux) in cluster `sentinel-prod`, deployment circuit breaker + rollback enabled, `minimum_healthy_percent=0` / `maximum_percent=100` to prevent dual-writer SQLite contention, ECS Exec enabled. |
| **Container Registry** | Amazon ECR | Private repositories `sentinel-prod/ui`, `sentinel-prod/stream`, `sentinel-prod/xgboost` with scan-on-push and 10-image lifecycle expiration. |
| **Event Bus (SQS)** | Amazon SQS | `sentinel-prod-transactions` & `sentinel-prod-decisions` standard queues with `24h` retention (`86400s`), `256 KiB` max message size, `sqs_managed_sse_enabled = true`. |
| **Data & Secrets** | S3 + SSM Parameter Store | `sentinel-prod-data-<AWS_ACCOUNT_ID>` (AES256 SSE, public access blocked) stores `holdout/*.jsonl.gz`; `/sentinel-prod/model-api-key` and `/sentinel-prod/control-key` stored as `SecureString` and injected at task startup. |
| **Observability** | CloudWatch + SNS | Container Insights (`Performance`), log groups `/ecs/sentinel-prod/{ui,stream,xgboost}` (14-day retention), custom namespace `Sentinel/prod`, 7 metric alarms routing to `sentinel-prod-alerts`, and `BLOCK` events routed to `sentinel-prod-fraud-actions`. |
| **CI/CD** | GitHub Actions + OIDC | `ci.yml` runs 4 pytest suites + Terraform checks; `deploy.yml` assumes `arn:aws:iam::<AWS_ACCOUNT_ID>:role/sentinel-github-deploy` via `token.actions.githubusercontent.com` OIDC (no static AWS keys in GitHub). |

---

## 2. Dual Event-Bus Architecture & AWS Free Plan SCP Adaptation

Originally designed around Amazon Kinesis Data Streams (`stream_backend = "kinesis"` in `ap-south-1`), the deployment was adapted cleanly to support **Amazon SQS** (`stream_backend = "sqs"`) in **`ap-southeast-2`** to comply with AWS Free Plan Service Control Policies (SCPs) that restrict regional operations outside the home region and disallow Kinesis stream provisioning.

### Code & Infrastructure Parity (`infra/kinesis.tf` & `stream/sentinel_stream/bus.py`)

```mermaid
sequenceDiagram
    participant P as "Traffic Producer (MixSource)"
    participant Q1 as "SQS sentinel-prod-transactions"
    participant C as "Processor (Champion/Shadow)"
    participant GPU as "Hyperstack Models (:8000/:8001/:8002)"
    participant DB as "SQLite WAL (/data/sentinel.db)"
    participant Q2 as "SQS sentinel-prod-decisions"
    participant SNS as "SNS sentinel-prod-fraud-actions"

    P->>Q1: "SendMessageBatch (<=10, exponential backoff)"
    C->>Q1: "ReceiveMessage (WaitTimeSeconds=5, auto_ack=False)"
    C->>GPU: "Parallel ThreadPoolExecutor POST /score (X-API-Key)"
    GPU-->>C: "fraud_probability, decision, reason_codes, explanation"
    C->>DB: "INSERT OR IGNORE ON event_id"
    C->>Q2: "SendMessageBatch (full model comparison + action)"
    opt Decision == BLOCK
        C->>SNS: "Publish BLOCK_AND_ALERT payload"
    end
    C->>Q1: "DeleteMessageBatch (ack after local commit)"
```

- **Conditional IaC (`infra/kinesis.tf`, `infra/ecs.tf`, `infra/monitoring.tf`):** Setting `stream_backend = "sqs"` swaps `aws_kinesis_stream.this` for `aws_sqs_queue.this`, swaps IAM task permissions from Kinesis/KMS to scoped SQS actions (`sqs:SendMessage`, `sqs:ReceiveMessage`, `sqs:DeleteMessage`, `sqs:GetQueueAttributes`, `sqs:GetQueueUrl`), and switches the CloudWatch `stream_lag` alarm from `AWS/Kinesis:GetRecords.IteratorAgeMilliseconds` (`> 60000 ms`) to `AWS/SQS:ApproximateAgeOfOldestMessage` (`> 60 s`).
- **Buffered Producer & Long-Polling Consumer (`bus.py`):**
  - `SqsProducer` respects SQS's 10-message `SendMessageBatch` ceiling (`MAX_SQS_BATCH = 10`) and retries partial batch failures up to 5 attempts (`0.2 * 2**attempt` backoff).
  - `SqsReader` operates with `auto_ack=False`, holding `ReceiptHandle`s until `Store.insert()` commits to SQLite WAL (`event_id UNIQUE` + `INSERT OR IGNORE` prevents duplicate analytics rows under at-least-once redelivery).
- **Trade-off vs. Kinesis:** Unlike Kinesis `ShardReader` (`TRIM_HORIZON` 24-hour replay to rebuild SQLite on Fargate task replacement), SQS deletes acknowledged messages upon consumption (`Processor.rebuild()` explicitly returns `0` when `_backend() == "sqs"`). Durable downstream persistence in production would attach an S3/Firehose or DynamoDB/Aurora consumer directly to `sentinel-prod-decisions`.

---

## 3. Champion / Shadow Scoring & Fail-Closed Reliability

`stream/sentinel_stream/processor.py` decouples decision authority from experimental model monitoring:

1. **Concurrent Model Evaluation:** `score_batch()` dispatches the incoming transaction batch concurrently (`ThreadPoolExecutor(max_workers=3)`) to all ready endpoints (`xgboost`, `lora`, `qlora`).
2. **Health Circuit Breaking:** `ModelClient` caches endpoint health and enforces a 15–30 second back-off (`retry_at`) after HTTP or network errors so an offline GPU endpoint never stalls live traffic.
3. **Champion Priority + Fail-Closed Fallback:**
   - Primary decision comes from `CHAMPION` (`xgboost`).
   - If the champion fails, the processor falls back to the first healthy shadow model (`lora`, then `qlora`).
   - If **all** models fail, `score_batch()` fails closed to `decision = "REVIEW"`, `champion = "none"`, `action = "STEP_UP_AUTH"`, and increments `NoModel` in CloudWatch, triggering `sentinel-prod-models-unreachable` -> SNS alert. It **never auto-approves** during a scoring outage.
4. **Action Mapping (`stream/sentinel_stream/__init__.py`):**
   - `ALLOW` -> `APPROVE` ("Non-fraud: payment approved, no further action needed.")
   - `REVIEW` -> `STEP_UP_AUTH` ("Suspicious: OTP step-up sent to the customer and case queued for an analyst.")
   - `BLOCK` -> `BLOCK_AND_ALERT` ("Fraud: payment blocked, card frozen, customer and fraud team alerted.") + SNS publish to `sentinel-prod-fraud-actions`.

---

## 4. Security, Isolation & Compliance Implementations

### Implemented Controls

| Control Area | Implementation | Verification Evidence |
|---|---|---|
| **Network & Account Isolation** | Dedicated VPC `10.40.0.0/16`; Fargate SG `sentinel-prod-app` permits inbound `:8501` and `:8003` **only** from `sentinel-prod-alb` SG; `ops.py check` enforces zero name collisions and VPC quota checks prior to deployment. | `infra/network.tf`, `scripts/ops.py` |
| **Encryption at Rest & Secrets Hygiene** | S3 buckets enforce AES256 SSE and `block_public_acls/policy`, `ignore_public_acls`, `restrict_public_buckets`; SQS queues enforce `sqs_managed_sse_enabled = true`; API and control keys live in SSM `SecureString` (`/sentinel-prod/*`); UI locks connection fields (`UI_LOCK_CONNECTIONS=1`). | `infra/ecs.tf`, `infra/kinesis.tf`, `infra/bootstrap/main.tf` |
| **API Authentication** | Hyperstack `/score` and `/stats` validate `X-API-Key` using constant-time `hmac.compare_digest`; stream `/live/api/producer` and `/live/api/inject` validate `X-Control-Key` using `hmac.compare_digest`; Hyperstack firewall exposes only TCP `22, 8000, 8001, 8002`. | `sentinel/infer.py`, `xgboost_benchmark/server.py`, `stream/sentinel_stream/api.py` |
| **Least-Privilege IAM & OIDC** | No long-lived AWS keys in GitHub. `sentinel-github-deploy` trusts only `repo:<owner>/Sentinel-GPU-Training-and-Deployment:ref:refs/heads/main` and `:environment:production`. ECS task policy scopes `cloudwatch:PutMetricData` via `StringEquals cloudwatch:namespace = "Sentinel/prod"`, exact S3 bucket ARNs, and exact SQS queue ARNs. | `infra/bootstrap/main.tf`, `infra/ecs.tf` |
| **Deterministic Auditability** | Every decision emits structured JSON (`transaction_id`, `fraud_probability`, `decision`, `confidence`, `reason_codes`, `explanation`), persists per-model predictions in SQLite, and forwards full payloads to `sentinel-prod-decisions`. | `sentinel/infer.py`, `stream/sentinel_stream/store.py` |
| **AWS Free Plan SCP Compliance** | `ap-southeast-2` home-region pinning and `stream_backend=sqs` bypass SCP blocks on non-home regions and Kinesis while preserving encryption, IAM scoping, and monitoring alarms. | `infra/variables.tf`, `docs/execution-logs/aws-sqs-deployment-summary.txt` |

### Implemented System vs. Enterprise Production Target Boundary (Planned / Roadmap)

To maintain rigorous engineering accuracy for audit and architecture reviews, the table below delineates what is **implemented and verified today** from the **enterprise production target architecture (Planned / Roadmap)**:

| Dimension | Implemented & Verified (`2026-12-06`) | Target Production Architecture (Planned / Roadmap) |
|---|---|---|
| **Model Hosting & Data Boundary** | Hyperstack RTX A4000 VM over HTTP + `X-API-Key` (`<HYPERSTACK_VM_IP>:8000-8002`) | Private AWS SageMaker / Multi-AZ EKS GPU pools behind VPC endpoints & PrivateLink (strict zero data egress + end-to-end TLS) |
| **Event Transport** | Amazon SQS (`ap-southeast-2`, 24h retention, SSE-SQS) verified live; Kinesis (`ap-south-1` default) verified via `moto` | Multi-partition/multi-shard Kinesis or MSK with DLQs, durable checkpoints, and immutable S3 audit lake |
| **Feature State & Storage** | Prebuilt `fmt-v1` prompts + SQLite WAL in Fargate task | Point-in-time online feature store (ElastiCache Redis) + Aurora PostgreSQL |
| **Explanations & Alignment** | 9-logit multi-task classifier + deterministic reason-code templates | CPT -> SFT -> DPO + explicit supporting-feature factual grounding gate |
| **Downstream Actions & Failure Policy** | `BLOCK_AND_ALERT` / `STEP_UP_AUTH` action payloads emitted on decisions queue + SNS topic; fail-closed to `REVIEW` | Downstream OTP gateway, analyst case-management queue, and idempotent card-control gateway with acknowledgements, reconciliation, and caller-side amount-tiered degradation ladder |
| **Shadow Isolation** | Concurrent `ThreadPoolExecutor` join in `score_batch()` (slow challenger can delay batch) | Asynchronous decoupled shadow fan-out with strict champion SLA deadlines |
