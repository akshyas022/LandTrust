"""
Ledger experiments: tamper detection, admission control, throughput, Merkle proofs,
and collusion resistance. Usage: python -m experiments.run_ledger
"""
from __future__ import annotations

import copy
import json
import random
import time
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from landtrust.ledger import (Authority, LandLedger, canon, commit, make_record,
                              merkle_proof, merkle_root, new_salt, record_digest,
                              verify_proof, H)

OUT = Path("results")
OUT.mkdir(exist_ok=True)
AUTH_NAMES = ["SubRegistrar", "LandResourcesDept", "IncomeTaxDept", "Registrar"]


def build_chain(n_blocks=20, per_block=32, k=3, seed=0):
    random.seed(seed)
    auths = [Authority(n) for n in AUTH_NAMES]
    L = LandLedger(auths, k=k, proposer=auths[-1])
    owners = {}
    tx = 0
    for b in range(n_blocks):
        for _ in range(per_block):
            parcel = random.randrange(5000)
            seller = owners.get(parcel, commit(f"genesis-{parcel}", b"g"))
            buyer = commit(f"person-{random.randrange(10**6)}", new_salt())
            rec = make_record(f"tx{tx}", parcel, seller, buyer, H(str(tx).encode()).hex(),
                              "clear", random.random() * 0.1, "m" * 64, "e" * 64, ts=float(tx))
            d = record_digest(rec)
            ends = {a.name: a.sign(d) for a in auths[:k]}
            ok, why = L.submit(rec, ends)
            assert ok, why
            owners[parcel] = buyer
            tx += 1
        L.seal(ts=float(b))
    return L, auths


# ----------------------------------------------------------------- tampering
ATTACKS = {
    "edit_field": "change one field (e.g. buyer commitment) of a committed record",
    "edit_and_fix_merkle": "edit a record and recompute the block Merkle root and hash",
    "delete_record": "remove one committed record from a block",
    "reorder_records": "swap two records inside a block",
    "insert_forged_record": "insert a record with forged endorsements",
    "replay_record": "duplicate a committed record into a later block",
    "replace_block": "rebuild an entire block with new contents and re-link successors",
    "truncate_tail": "drop the most recent blocks from one replica",
}


def attack(L: LandLedger, kind: str, rng: random.Random):
    blocks = copy.deepcopy(L.blocks)
    i = rng.randrange(len(blocks) - 1)
    b = blocks[i]
    if kind == "edit_field":
        t = rng.choice(b["txs"])
        t["rec"]["buyer"] = H(b"attacker").hex()
    elif kind == "edit_and_fix_merkle":
        t = rng.choice(b["txs"])
        t["rec"]["buyer"] = H(b"attacker").hex()
        b["header"]["root"] = merkle_root([record_digest(x["rec"]) for x in b["txs"]]).hex()
        b["hash"] = H(canon(b["header"])).hex()
    elif kind == "delete_record":
        b["txs"].pop(rng.randrange(len(b["txs"])))
    elif kind == "reorder_records":
        a, c = rng.sample(range(len(b["txs"])), 2)
        b["txs"][a], b["txs"][c] = b["txs"][c], b["txs"][a]
    elif kind == "insert_forged_record":
        forged = [Authority(n) for n in AUTH_NAMES]
        rec = make_record("forged", 1, "x", H(b"attacker").hex(), "d", "clear", 0.0, "m", "e", 0.0)
        d = record_digest(rec)
        b["txs"].append(dict(rec=rec, end={a.name: a.sign(d).hex() for a in forged[:3]}))
    elif kind == "replay_record":
        j = rng.randrange(i + 1, len(blocks))
        blocks[j]["txs"].append(copy.deepcopy(rng.choice(b["txs"])))
        i = j                                   # the tampered block is the later one
    elif kind == "replace_block":
        # attacker without the proposer key rebuilds block i and re-links the suffix
        fake = Authority("attacker")
        b["txs"] = b["txs"][: len(b["txs"]) // 2]
        b["header"]["root"] = merkle_root([record_digest(x["rec"]) for x in b["txs"]]).hex()
        b["header"]["n"] = len(b["txs"])
        hh = H(canon(b["header"]))
        b["hash"], b["sig"] = hh.hex(), fake.sign(hh).hex()
        for j in range(i + 1, len(blocks)):
            blocks[j]["header"]["prev"] = blocks[j - 1]["hash"]
            hh = H(canon(blocks[j]["header"]))
            blocks[j]["hash"], blocks[j]["sig"] = hh.hex(), fake.sign(hh).hex()
    elif kind == "truncate_tail":
        blocks = blocks[: max(1, len(blocks) - rng.randrange(1, 5))]
    return blocks, i


def tamper_experiment(L, trials=100, replicas=4, seed=1):
    rng = random.Random(seed)
    rows = []
    honest_head = L.blocks[-1]["hash"]
    honest_len = len(L.blocks)
    for kind in ATTACKS:
        det, loc = 0, 0
        for _ in range(trials):
            blocks, i = attack(L, kind, rng)
            faults = L.audit(blocks)
            # replica cross-check: honest replicas report their head hash/height
            head_mismatch = (len(blocks) != honest_len) or (blocks[-1]["hash"] != honest_head)
            detected = bool(faults) or head_mismatch
            det += detected
            loc += bool(faults) and min(f[0] for f in faults) == i
        rows.append(dict(attack=kind, description=ATTACKS[kind], trials=trials,
                         detection_rate=det / trials,
                         localised_to_block=loc / trials if kind != "truncate_tail" else np.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------- admission control
def admission_experiment(seed=2):
    """Submit adversarial transactions to a live ledger and count what is admitted."""
    rng = random.Random(seed)
    auths = [Authority(n) for n in AUTH_NAMES]
    L = LandLedger(auths, k=3, proposer=auths[-1])
    owner = {}
    for p in range(1000):                       # genesis registrations
        o = commit(f"o{p}", b"s")
        rec = make_record(f"g{p}", p, "genesis", o, "d", "clear", 0.0, "m", "e", 0.0)
        L.owner[p] = "genesis"
        d = record_digest(rec)
        L.submit(rec, {a.name: a.sign(d) for a in auths[:3]})
        owner[p] = o
    L.seal(0.0)
    res = []
    scenarios = ["legitimate", "double_sale", "replay", "two_endorsements_only",
                 "forged_endorsements", "ai_block_no_override", "ai_block_with_override"]
    for sc in scenarios:
        admitted = 0
        n = 300
        for t in range(n):
            p = rng.randrange(1000)
            buyer = commit(f"b{sc}{t}", new_salt())
            tier = "block" if sc.startswith("ai_block") else "clear"
            seller = owner[p]
            if sc == "double_sale":
                seller = commit(f"o{p}-previous", b"s")      # no longer the owner
            rec = make_record(f"{sc}-{t}", p, seller, buyer, "d", tier, 0.9, "m", "e", float(t))
            d = record_digest(rec)
            ends = {a.name: a.sign(d) for a in auths[:3]}
            if sc == "two_endorsements_only":
                ends = {a.name: a.sign(d) for a in auths[:2]}
            if sc == "forged_endorsements":
                ends = {n_: Authority(n_).sign(d) for n_ in AUTH_NAMES[:3]}
            if sc == "replay":
                # first commit legitimately, then replay the identical record
                L.submit(rec, ends)
                owner[p] = buyer
                rec = dict(rec)
                rec["seller"] = buyer
                rec_d = record_digest(rec)
                ends = {a.name: a.sign(rec_d) for a in auths[:3]}
                rec["tx_id"] = f"{sc}-{t}"
            ok, why = L.submit(rec, ends, override=(sc == "ai_block_with_override"))
            if ok:
                admitted += 1
                owner[p] = buyer
        res.append(dict(scenario=sc, submitted=n, admitted=admitted, admitted_rate=admitted / n))
    L.seal(1.0)
    return pd.DataFrame(res), L.rejections


# ---------------------------------------------------------------- throughput
def throughput_experiment():
    rows = []
    auths = [Authority(n) for n in AUTH_NAMES]
    for k in [1, 3, 4]:
        for bs in [64, 256, 1024]:
            L = LandLedger(auths, k=k, proposer=auths[-1])
            recs = []
            for t in range(bs * 3):
                rec = make_record(f"t{t}", t, "g", commit(str(t), b"s"), "d", "clear", 0.1, "m", "e", float(t))
                recs.append(rec)
            t0 = time.perf_counter()
            for t, rec in enumerate(recs):
                d = record_digest(rec)
                L.submit(rec, {a.name: a.sign(d) for a in auths[:k]})
                if (t + 1) % bs == 0:
                    L.seal(float(t))
            elapsed = time.perf_counter() - t0
            t1 = time.perf_counter()
            faults = L.audit()
            audit = time.perf_counter() - t1
            assert not faults
            rows.append(dict(endorsements_k=k, block_size=bs, tx=len(recs),
                             commit_tps=len(recs) / elapsed, audit_tps=len(recs) / audit))
    return pd.DataFrame(rows)


def merkle_experiment():
    rows = []
    for n in [2 ** e for e in range(4, 21, 2)]:
        leaves = [str(i).encode() for i in range(n)]
        root = merkle_root(leaves)
        idx = n // 3
        pr = merkle_proof(leaves, idx)
        reps, best = 2000, float("inf")
        for _ in range(7):                       # best of 7 repeats (robust to noise)
            t0 = time.perf_counter()
            for _ in range(reps):
                ok = verify_proof(leaves[idx], pr, root)
            best = min(best, (time.perf_counter() - t0) / reps)
        dt = best
        assert ok
        rows.append(dict(records=n, proof_hashes=len(pr), proof_bytes=len(pr) * 33,
                         verify_us=dt * 1e6))
    return pd.DataFrame(rows)


# ----------------------------------------------------------- collusion analysis
def p_collusion(n, k, p):
    """P(at least k of n independent endorsers are compromised)."""
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def collusion_experiment(mc=200000, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for n in [4, 7]:
        for k in range(1, n + 1):
            for p in [0.05, 0.10, 0.20]:
                sim = np.mean(rng.binomial(n, p, mc) >= k)
                rows.append(dict(n=n, k=k, p_compromise=p, analytic=p_collusion(n, k, p), monte_carlo=sim))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t0 = time.time()
    L, auths = build_chain()
    assert not L.audit()
    te = tamper_experiment(L)
    te.to_csv(OUT / "ledger_tamper.csv", index=False)
    print(te)
    adm, rej = admission_experiment()
    adm.to_csv(OUT / "ledger_admission.csv", index=False)
    json.dump(rej, open(OUT / "ledger_rejections.json", "w"), indent=2)
    print(adm, rej)
    tp = throughput_experiment()
    tp.to_csv(OUT / "ledger_throughput.csv", index=False)
    print(tp)
    mk = merkle_experiment()
    mk.to_csv(OUT / "ledger_merkle.csv", index=False)
    print(mk)
    co = collusion_experiment()
    co.to_csv(OUT / "ledger_collusion.csv", index=False)
    print(co[co.n == 4])
    import platform
    import cryptography
    json.dump(dict(python=platform.python_version(), machine=platform.machine(),
                   processor=platform.processor() or "unknown", cryptography=cryptography.__version__,
                   cpu_count=__import__("os").cpu_count()),
              open(OUT / "ledger_env.json", "w"), indent=2)
    print(f"done in {time.time() - t0:.0f}s")
