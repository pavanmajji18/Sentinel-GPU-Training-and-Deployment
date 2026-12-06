"""Event bus (Amazon Kinesis Data Streams or Amazon SQS): producer -> scorer -> downstream consumers.

    KinesisProducer / SqsProducer   buffered produce / poll / flush with retry of failed items.
    ShardReader / SqsReader         reads transactions and reports lag.
Env: AWS_REGION, STREAM_BACKEND=kinesis|sqs, KINESIS_ENDPOINT / SQS_ENDPOINT (local moto / LocalStack only),
     KINESIS_CREATE=1 / SQS_CREATE=1 (create missing streams/queues locally; on AWS Terraform owns them).
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("sentinel.bus")

MAX_BATCH = 500                    # Kinesis PutRecords limit per call
MAX_SQS_BATCH = 10                 # SQS SendMessageBatch / DeleteMessageBatch limit per call
FLUSH_EVERY_S = 0.2


def stream_backend() -> str:
    """Return 'sqs' or 'kinesis' from STREAM_BACKEND (or infer from SQS queue URL)."""
    b = os.getenv("STREAM_BACKEND", "").strip().lower()
    if b in ("kinesis", "sqs"):
        return b
    tx = os.getenv("STREAM_TRANSACTIONS", "")
    return "sqs" if tx.startswith(("http://", "https://")) and not os.getenv("KINESIS_ENDPOINT") else "kinesis"


def kinesis_client():
    import boto3
    from botocore.config import Config

    return boto3.client("kinesis", endpoint_url=os.getenv("KINESIS_ENDPOINT") or None,
                        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}, connect_timeout=5, read_timeout=20))


def sqs_client():
    import boto3
    from botocore.config import Config

    return boto3.client("sqs", endpoint_url=os.getenv("SQS_ENDPOINT") or None,
                        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}, connect_timeout=5, read_timeout=25))


def ensure_streams(client, names: List[str], shards: int = 1, wait_s: float = 60) -> None:
    """Create any missing stream and wait until it is ACTIVE (local development; Terraform does this on AWS)."""
    for name in names:
        try:
            client.describe_stream_summary(StreamName=name)
        except client.exceptions.ResourceNotFoundException:
            client.create_stream(StreamName=name, ShardCount=shards)
            logger.info("created Kinesis stream %s", name)
    deadline = time.time() + wait_s
    for name in names:
        while time.time() < deadline:
            if client.describe_stream_summary(StreamName=name)["StreamDescriptionSummary"]["StreamStatus"] == "ACTIVE":
                break
            time.sleep(0.5)


def ensure_queues(client, names: List[str]) -> Dict[str, str]:
    """Create any missing SQS queue (local development; Terraform does this on AWS)."""
    urls = {}
    for name in names:
        qname = name.rsplit("/", 1)[-1] if name.startswith(("http://", "https://")) else name
        urls[name] = client.create_queue(QueueName=qname)["QueueUrl"]
    return urls


def _key(key) -> str:
    k = key.decode() if isinstance(key, bytes) else str(key or "")
    return (k or "none")[:256]


class _BufferedProducer:
    """produce() buffers; poll() sends when the buffer is big or old; flush() sends everything now."""

    max_batch = MAX_BATCH

    def __init__(self):
        self.buf: Dict[str, List[dict]] = {}
        self.last = time.time()
        self.sent = self.failed = 0

    def _item(self, key, value) -> dict:
        raise NotImplementedError

    def _put(self, stream: str, recs: List[dict]) -> int:
        raise NotImplementedError

    def produce(self, stream: str, key=None, value=None) -> None:
        self.buf.setdefault(stream, []).append(self._item(key, value))

    def poll(self, _timeout: float = 0) -> int:
        n = sum(len(v) for v in self.buf.values())
        if n >= self.max_batch or (n and time.time() - self.last >= FLUSH_EVERY_S):
            return self.flush()
        return 0

    def flush(self, _timeout: Optional[float] = None) -> int:
        n = 0
        for stream, recs in list(self.buf.items()):
            for i in range(0, len(recs), self.max_batch):
                n += self._put(stream, recs[i:i + self.max_batch])
        self.buf.clear()
        self.last = time.time()
        return n


class KinesisProducer(_BufferedProducer):
    """Buffered Kinesis PutRecords producer."""

    max_batch = MAX_BATCH

    def __init__(self, client=None):
        super().__init__()
        self.client = client or kinesis_client()
        if os.getenv("KINESIS_CREATE") == "1":
            from sentinel_stream import STREAM_DECISIONS, STREAM_TX
            ensure_streams(self.client, [STREAM_TX, STREAM_DECISIONS])

    def _item(self, key, value) -> dict:
        data = value if isinstance(value, bytes) else json.dumps(value, default=str).encode()
        return {"Data": data, "PartitionKey": _key(key)}

    def _put(self, stream: str, recs: List[dict]) -> int:
        for attempt in range(5):
            r = self.client.put_records(StreamName=stream, Records=recs)
            if not r.get("FailedRecordCount"):
                self.sent += len(recs)
                return len(recs)
            # keep only the throttled / failed records and retry them with back-off
            failed = [rec for rec, res in zip(recs, r["Records"]) if res.get("ErrorCode")]
            self.sent += len(recs) - len(failed)
            recs = failed
            time.sleep(0.2 * 2 ** attempt)
        self.failed += len(recs)
        logger.warning("dropped %d records for %s after retries", len(recs), stream)
        return 0


class SqsProducer(_BufferedProducer):
    """Buffered SQS SendMessageBatch producer."""

    max_batch = MAX_SQS_BATCH

    def __init__(self, client=None):
        super().__init__()
        self.client = client or sqs_client()
        self._urls: Dict[str, str] = {}
        if os.getenv("SQS_CREATE") == "1" or os.getenv("KINESIS_CREATE") == "1":
            from sentinel_stream import STREAM_DECISIONS, STREAM_TX
            self._urls.update(ensure_queues(self.client, [STREAM_TX, STREAM_DECISIONS]))

    def _url(self, stream: str) -> str:
        if stream.startswith(("http://", "https://")):
            return stream
        if stream not in self._urls:
            self._urls[stream] = self.client.get_queue_url(QueueName=stream)["QueueUrl"]
        return self._urls[stream]

    def _item(self, _key, value) -> dict:
        body = value.decode() if isinstance(value, bytes) else json.dumps(value, default=str)
        return {"MessageBody": body}

    def _put(self, stream: str, recs: List[dict]) -> int:
        url = self._url(stream)
        entries = [{"Id": str(i), **rec} for i, rec in enumerate(recs)]
        total = 0
        for attempt in range(5):
            r = self.client.send_message_batch(QueueUrl=url, Entries=entries)
            failed_ids = {f["Id"] for f in r.get("Failed", [])}
            ok = len(entries) - len(failed_ids)
            self.sent += ok
            total += ok
            if not failed_ids:
                return total
            entries = [e for e in entries if e["Id"] in failed_ids]
            time.sleep(0.2 * 2 ** attempt)
        self.failed += len(entries)
        logger.warning("dropped %d SQS messages for %s after retries", len(entries), stream)
        return total


class ShardReader:
    """Reads every shard of one stream. start: LATEST | TRIM_HORIZON | a POSIX timestamp (AT_TIMESTAMP)."""

    def __init__(self, stream: str, client=None, start="LATEST", limit: int = 100):
        self.stream, self.client, self.limit = stream, client or kinesis_client(), limit
        self.start = start
        self.its: Dict[str, Optional[str]] = {}       # shard id -> iterator (None = shard closed and drained)
        self.seq: Dict[str, str] = {}                 # shard id -> last sequence number read
        self.lag_ms: Dict[str, int] = {}
        self.listed = 0.0
        self.next_call: Dict[str, float] = {}

    def _iterator(self, shard: str) -> str:
        kw: dict = {"StreamName": self.stream, "ShardId": shard}
        if shard in self.seq:
            kw.update(ShardIteratorType="AFTER_SEQUENCE_NUMBER", StartingSequenceNumber=self.seq[shard])
        elif isinstance(self.start, (int, float)):
            kw.update(ShardIteratorType="AT_TIMESTAMP", Timestamp=datetime.fromtimestamp(self.start, timezone.utc))
        else:
            kw.update(ShardIteratorType=self.start)
        return self.client.get_shard_iterator(**kw)["ShardIterator"]

    def _list(self) -> None:
        """Pick up new shards (resharding). Re-listed every 60 s."""
        shards, token = [], None
        while True:
            r = self.client.list_shards(NextToken=token) if token else self.client.list_shards(StreamName=self.stream)
            shards += r["Shards"]
            token = r.get("NextToken")
            if not token:
                break
        for s in shards:
            if s["ShardId"] not in self.its:
                self.its[s["ShardId"]] = self._iterator(s["ShardId"])
        self.listed = time.time()

    @property
    def lag(self) -> Optional[int]:
        return max(self.lag_ms.values()) if self.lag_ms else None

    def ack(self) -> None:
        return None

    def read(self) -> Tuple[List[dict], bool]:
        """One GetRecords per open shard (max 5 calls / s / shard). Returns (decoded records, caught_up)."""
        if not self.its or time.time() - self.listed > 60:
            self._list()
        out, caught_up = [], True
        for shard, it in list(self.its.items()):
            if it is None or time.time() < self.next_call.get(shard, 0):
                continue
            try:
                r = self.client.get_records(ShardIterator=it, Limit=self.limit)
            except self.client.exceptions.ExpiredIteratorException:
                self.its[shard] = self._iterator(shard)
                continue
            except self.client.exceptions.ProvisionedThroughputExceededException:
                self.next_call[shard] = time.time() + 1
                caught_up = False
                continue
            self.next_call[shard] = time.time() + 0.21
            for rec in r["Records"]:
                self.seq[shard] = rec["SequenceNumber"]
                try:
                    out.append(json.loads(rec["Data"]))
                except ValueError:
                    logger.warning("skipping non-JSON record %s", rec["SequenceNumber"])
            self.its[shard] = r.get("NextShardIterator")       # None once a closed (resharded) shard is drained
            self.lag_ms[shard] = int(r.get("MillisBehindLatest") or 0)
            if r["Records"] or self.lag_ms[shard] > 0:
                caught_up = False
        return out, caught_up


class SqsReader:
    """Long-polls an SQS queue. ack() deletes processed messages for at-least-once delivery."""

    def __init__(self, stream: str, client=None, limit: int = 10, wait_s: int = 5, auto_ack: bool = True):
        self.stream, self.client = stream, client or sqs_client()
        self.limit = min(max(1, limit), MAX_SQS_BATCH)
        self.wait_s, self.auto_ack = wait_s, auto_ack
        self._url_cache: Optional[str] = None
        self._pending: List[str] = []
        self.lag_ms: Optional[int] = None

    def _url(self) -> str:
        if self._url_cache is None:
            self._url_cache = self.stream if self.stream.startswith(("http://", "https://")) else \
                self.client.get_queue_url(QueueName=self.stream)["QueueUrl"]
        return self._url_cache

    @property
    def lag(self) -> Optional[int]:
        return self.lag_ms

    def ack(self) -> None:
        if not self._pending:
            return
        url = self._url()
        for i in range(0, len(self._pending), MAX_SQS_BATCH):
            entries = [{"Id": str(j), "ReceiptHandle": rh} for j, rh in enumerate(self._pending[i:i + MAX_SQS_BATCH])]
            self.client.delete_message_batch(QueueUrl=url, Entries=entries)
        self._pending.clear()

    def read(self) -> Tuple[List[dict], bool]:
        r = self.client.receive_message(
            QueueUrl=self._url(),
            MaxNumberOfMessages=self.limit,
            WaitTimeSeconds=self.wait_s,
            AttributeNames=["SentTimestamp"],
        )
        msgs = r.get("Messages", [])
        out, sent_ts = [], []
        for m in msgs:
            try:
                out.append(json.loads(m["Body"]))
            except ValueError:
                logger.warning("skipping non-JSON SQS message %s", m.get("MessageId"))
            self._pending.append(m["ReceiptHandle"])
            ts = m.get("Attributes", {}).get("SentTimestamp")
            if ts:
                sent_ts.append(int(ts))
        self.lag_ms = max(0, int(time.time() * 1000) - min(sent_ts)) if sent_ts else 0
        if self.auto_ack and self._pending:
            self.ack()
        return out, not msgs


def make_producer(client=None):
    return SqsProducer(client) if stream_backend() == "sqs" else KinesisProducer(client)


def make_reader(stream: str, client=None, start="LATEST", limit: int = 100, auto_ack: bool = True):
    if stream_backend() == "sqs":
        return SqsReader(stream, client, limit=limit, auto_ack=auto_ack)
    return ShardReader(stream, client, start=start, limit=limit)
