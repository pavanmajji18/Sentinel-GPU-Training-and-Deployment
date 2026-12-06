# Event bus: Amazon Kinesis Data Streams (default) or Amazon SQS (when stream_backend = "sqs" on AWS Free Plan).
#   <name>-transactions  producer -> scorer
#   <name>-decisions     every scored transaction + its action (APPROVE / STEP_UP_AUTH / BLOCK_AND_ALERT): the
#                        "further action" hook for downstream systems
# Both kept 24 h; destroyed with the stack.

locals {
  streams    = { transactions = 24, decisions = 24 } # name => retention hours
  is_kinesis = var.stream_backend == "kinesis"
  is_sqs     = var.stream_backend == "sqs"
}

resource "aws_kinesis_stream" "this" {
  for_each         = local.is_kinesis ? local.streams : {}
  name             = "${local.name}-${each.key}"
  retention_period = each.value
  shard_count      = 1
  encryption_type  = "KMS"
  kms_key_id       = "alias/aws/kinesis"
  stream_mode_details {
    stream_mode = "PROVISIONED"
  }
}

resource "aws_sqs_queue" "this" {
  for_each                  = local.is_sqs ? local.streams : {}
  name                      = "${local.name}-${each.key}"
  message_retention_seconds = each.value * 3600
  sqs_managed_sse_enabled   = true
}
