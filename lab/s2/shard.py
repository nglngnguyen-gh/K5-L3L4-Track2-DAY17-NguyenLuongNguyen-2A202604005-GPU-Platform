"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.

Fixes:
1. Key: sharding by depot ("HCM") puts every parcel of a depot on one worker; depots are few
   and uneven, so one worker carries most of the load. Shard by the full parcel id instead:
   ids are unique, so they spread evenly.
2. Hash: built-in hash() of a str is salted per process (PYTHONHASHSEED), so each spawned
   worker computes a different shard for the same key -> some parcels kept twice, some by
   nobody. Use a deterministic hash (blake2b of the UTF-8 bytes), identical in every process.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    return parcel_id


def shard_of(key: str, n: int) -> int:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n
