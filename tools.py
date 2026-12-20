"""Protocol/row lookup for the official InfoSeek dense retrieval environment."""

import hashlib, json, mmap, os, struct, urllib.request
from pathlib import Path


class RowCorpus:
    def __init__(self, corpus, offsets):
        self.fd = os.open(corpus, os.O_RDONLY)
        self.offset_file = open(offsets, "rb")
        self.offsets = mmap.mmap(self.offset_file.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self.offsets) % 8 or len(self.offsets) < 16:
            raise ValueError("bad row offset file")
        self.n = len(self.offsets) // 8 - 1
        if (
            struct.unpack_from("<Q", self.offsets, self.n * 8)[0]
            != os.fstat(self.fd).st_size
        ):
            raise ValueError("corpus/offset size mismatch")

    def __getitem__(self, row):
        if not isinstance(row, int) or row < 0 or row >= self.n:
            raise IndexError(row)
        a, b = struct.unpack_from("<QQ", self.offsets, row * 8)
        return json.loads(os.pread(self.fd, b - a, a))

    def close(self):
        self.offsets.close()
        self.offset_file.close()
        os.close(self.fd)


def validate_arguments(args):
    if not isinstance(args, dict) or set(args) - {"queries", "top_k"}:
        raise ValueError("invalid tool fields")
    queries = args.get("queries")
    k = args.get("top_k", 3)
    if not isinstance(queries, list) or not 1 <= len(queries) <= 3:
        raise ValueError("queries must contain 1..3 strings")
    if any(not isinstance(q, str) or not q.strip() or len(q) > 2000 for q in queries):
        raise ValueError("invalid query")
    if type(k) != int or not 1 <= k <= 5:
        raise ValueError("top_k must be 1..5")
    return queries, k


def search(args, endpoint, environment_id):
    queries, k = validate_arguments(args)
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/retrieve",
        data=json.dumps(
            {"queries": queries, "topk": k, "return_scores": True}
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = json.load(r)
    return format_search_observation(args, raw, environment_id)


def format_search_observation(args, raw, environment_id):
    """Shared wire formatter for live retrieval and offline oracle-selected corpus rows.
    An unavailable retrieval score is null, never an invented similarity value.
    """
    queries, k = validate_arguments(args)
    if not isinstance(raw.get("result"), list) or len(raw["result"]) != len(queries):
        raise ValueError("invalid retriever result")
    groups = []
    for q, hits in zip(queries, raw["result"]):
        if not isinstance(hits, list) or len(hits) > k:
            raise ValueError("invalid hit count")
        docs = []
        for rank, h in enumerate(hits, 1):
            d = h["document"]
            content = d.get("contents")
            if not isinstance(content, str):
                raise ValueError("retriever returned no contents")
            score = h.get("score")
            if score is not None:
                import math

                if type(score) not in (int, float) or not math.isfinite(score):
                    raise ValueError("invalid score")
            docs.append(
                {
                    "rank": rank,
                    "doc_id": d.get("id"),
                    "title": content.split("\n", 1)[0],
                    "contents": content,
                    "score": score,
                    "contents_sha256": hashlib.sha256(content.encode()).hexdigest(),
                }
            )
        groups.append({"query": q, "documents": docs})
    return {
        "tool_version": "infoseek_official_search_v1",
        "environment_id": environment_id,
        "results": groups,
    }
