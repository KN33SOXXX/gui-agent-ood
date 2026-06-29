import hashlib
import json


def hash_text(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def hash_dict(d: dict) -> str:
    return hash_text(json.dumps(d, sort_keys=True, default=str))
