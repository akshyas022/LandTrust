"""
LandLedger: a permissioned, multi-authority, tamper-evident registry ledger.

Design
  * Records hold no personal data on-chain: parties appear only as salted SHA-256
    commitments; the salts live off-chain with the registrar (erasable).
  * Every record carries the AI risk tier, calibrated score, model-version hash and
    explanation hash, so each automated decision is itself auditable.
  * A record is committed only if (i) the seller owns the parcel in the ledger *state*
    (atomic mutation: no revenue-record lag), (ii) at least k of n statutory
    authorities (e.g. Sub-Registrar, Land Resources Dept., Income-Tax Dept.,
    Registrar) have endorsed it with Ed25519 signatures, and (iii) the AI tier is not
    "block" unless a human override endorsement is attached.
  * Blocks carry a Merkle root of their records, the previous block hash and the
    proposer's signature. Replicas hold independent copies; audits compare heads.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field

from cryptography.hazmat.primitives.asymmetric.ed25519 import (Ed25519PrivateKey,
                                                               Ed25519PublicKey)
from cryptography.exceptions import InvalidSignature


def H(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def commit(value: str, salt: bytes) -> str:
    return H(salt + value.encode()).hex()


# ---------------------------------------------------------------- Merkle tree
def merkle_root(leaves: list[bytes]) -> bytes:
    if not leaves:
        return H(b"")
    level = [H(b"\x00" + l) for l in leaves]          # domain-separated leaves
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [H(b"\x01" + level[i] + level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def merkle_proof(leaves: list[bytes], index: int) -> list[tuple[bytes, bool]]:
    level = [H(b"\x00" + l) for l in leaves]
    proof = []
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sib = index ^ 1
        proof.append((level[sib], sib < index))       # (hash, sibling-is-left)
        level = [H(b"\x01" + level[i] + level[i + 1]) for i in range(0, len(level), 2)]
        index //= 2
    return proof


def verify_proof(leaf: bytes, proof, root: bytes) -> bool:
    h = H(b"\x00" + leaf)
    for sib, is_left in proof:
        h = H(b"\x01" + sib + h) if is_left else H(b"\x01" + h + sib)
    return h == root


# ------------------------------------------------------------------ identities
@dataclass
class Authority:
    name: str
    sk: Ed25519PrivateKey = field(default_factory=Ed25519PrivateKey.generate)

    @property
    def pk(self) -> Ed25519PublicKey:
        return self.sk.public_key()

    def sign(self, msg: bytes) -> bytes:
        return self.sk.sign(msg)


def verify_sig(pk: Ed25519PublicKey, sig: bytes, msg: bytes) -> bool:
    try:
        pk.verify(sig, msg)
        return True
    except InvalidSignature:
        return False


# --------------------------------------------------------------------- records
def make_record(tx_id: str, parcel: int, seller_c: str, buyer_c: str, deed_hash: str,
                risk_tier: str, risk_score: float, model_hash: str, expl_hash: str,
                ts: float) -> dict:
    return dict(tx_id=tx_id, parcel=int(parcel), seller=seller_c, buyer=buyer_c,
                deed=deed_hash, tier=risk_tier, score=round(float(risk_score), 6),
                model=model_hash, expl=expl_hash, ts=ts)


def record_digest(rec: dict) -> bytes:
    return H(canon(rec))


class LandLedger:
    def __init__(self, authorities: list[Authority], k: int, proposer: Authority):
        self.auth = {a.name: a.pk for a in authorities}
        self.k = k
        self.proposer = proposer
        self.blocks: list[dict] = []
        self.owner: dict[int, str] = {}          # parcel -> owner commitment (state)
        self.seen: set[str] = set()
        self.pending: list[dict] = []
        self.rejections: dict[str, int] = {}

    # admission control ---------------------------------------------------------
    def _reject(self, why):
        self.rejections[why] = self.rejections.get(why, 0) + 1
        return False, why

    def submit(self, rec: dict, endorsements: dict[str, bytes], override: bool = False):
        d = record_digest(rec)
        if rec["tx_id"] in self.seen:
            return self._reject("replay")
        valid = sum(1 for n, s in endorsements.items() if n in self.auth and verify_sig(self.auth[n], s, d))
        if valid < self.k:
            return self._reject("insufficient_endorsements")
        if rec["tier"] == "block" and not override:
            return self._reject("ai_block")
        cur = self.owner.get(rec["parcel"])
        if cur is not None and cur != rec["seller"]:
            return self._reject("seller_not_owner")
        self.owner[rec["parcel"]] = rec["buyer"]               # atomic mutation
        self.seen.add(rec["tx_id"])
        self.pending.append(dict(rec=rec, end={n: s.hex() for n, s in endorsements.items()}))
        return True, "ok"

    def seal(self, ts: float | None = None):
        if not self.pending:
            return None
        leaves = [record_digest(p["rec"]) for p in self.pending]
        header = dict(height=len(self.blocks),
                      prev=self.blocks[-1]["hash"] if self.blocks else "00" * 32,
                      root=merkle_root(leaves).hex(), n=len(leaves),
                      ts=ts if ts is not None else time.time())
        hh = H(canon(header))
        blk = dict(header=header, hash=hh.hex(), sig=self.proposer.sign(hh).hex(), txs=self.pending)
        self.blocks.append(blk)
        self.pending = []
        return blk

    # audit -------------------------------------------------------------------
    def audit(self, blocks=None) -> list[tuple[int, str]]:
        """Return a list of (height, fault) for every inconsistency found."""
        blocks = self.blocks if blocks is None else blocks
        faults, prev = [], "00" * 32
        seen = set()
        ppk = self.proposer.pk
        for i, b in enumerate(blocks):
            h = b["header"]
            if h["prev"] != prev:
                faults.append((i, "broken_link"))
            if h["height"] != i:
                faults.append((i, "height"))
            leaves = [record_digest(t["rec"]) for t in b["txs"]]
            if merkle_root(leaves).hex() != h["root"] or h["n"] != len(leaves):
                faults.append((i, "merkle_mismatch"))
            hh = H(canon(h))
            if hh.hex() != b["hash"]:
                faults.append((i, "header_hash"))
            if not verify_sig(ppk, bytes.fromhex(b["sig"]), hh):
                faults.append((i, "proposer_signature"))
            for t in b["txs"]:
                d = record_digest(t["rec"])
                ok = sum(1 for n, s in t["end"].items()
                         if n in self.auth and verify_sig(self.auth[n], bytes.fromhex(s), d))
                if ok < self.k:
                    faults.append((i, "endorsement"))
                if t["rec"]["tx_id"] in seen:
                    faults.append((i, "duplicate_tx"))
                seen.add(t["rec"]["tx_id"])
            prev = b["hash"]
        return faults


def new_salt() -> bytes:
    return os.urandom(16)
