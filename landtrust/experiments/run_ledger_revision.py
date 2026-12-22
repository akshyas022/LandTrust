"""
Ledger experiments added in response to reviewers.
  (C9) false-positive rate of the audit on honest chains; scalability with chain length
  (C8) correlated (beta-binomial) authority compromise, analytic + Monte Carlo through the ledger
  (C7, C9) multi-process replicated deployment: commit latency and throughput vs replicas/volume
Usage: python -m experiments.run_ledger_revision
NOTE: replication uses a leader + quorum acknowledgement protocol over OS processes on one
machine. It is crash-fault-tolerant replication, not a Byzantine consensus protocol.
"""
import json
import multiprocessing as mp
import random
import time
from math import comb, lgamma, exp
from pathlib import Path

import numpy as np
import pandas as pd

from landtrust.ledger import (H, Authority, LandLedger, canon, commit, make_record, merkle_root,
                              new_salt, record_digest, verify_sig)

OUT = Path("results")
NAMES = ["SubRegistrar", "LandResourcesDept", "IncomeTaxDept", "Registrar"]


# ------------------------------------------------------------- false positives
def honest_chain(rng, auths, k, n_blocks, per_block):
    L = LandLedger(auths, k=k, proposer=auths[-1])
    owners, tx = {}, 0
    for b in range(n_blocks):
        for _ in range(per_block):
            p = rng.randrange(10 ** 6)
            seller = owners.get(p, "genesis")
            if p not in L.owner:
                L.owner[p] = seller
            buyer = commit(f"p{rng.random()}", new_salt())
            rec = make_record(f"t{tx}", p, seller, buyer, "d", "clear", 0.1, "m", "e", float(tx))
            d = record_digest(rec)
            ok, _ = L.submit(rec, {a.name: a.sign(d) for a in auths[:k]})
            assert ok
            owners[p] = buyer
            tx += 1
        L.seal(float(b))
    return L


def false_positive_experiment(trials=200, seed=11):
    rng = random.Random(seed)
    auths = [Authority(n) for n in NAMES]
    fp, recs = 0, 0
    for _ in range(trials):
        L = honest_chain(rng, auths, 3, rng.randint(1, 8), rng.randint(1, 40))
        fp += bool(L.audit())
        recs += sum(len(b["txs"]) for b in L.blocks)
    return dict(honest_chains=trials, records_audited=recs, chains_flagged=fp, false_positive_rate=fp / trials)


def chain_length_experiment():
    rows = []
    auths = [Authority(n) for n in NAMES]
    rng = random.Random(5)
    for total in (2_000, 8_000, 32_000):
        t0 = time.perf_counter()
        L = honest_chain(rng, auths, 3, total // 256, 256)
        commit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        assert not L.audit()
        audit_s = time.perf_counter() - t1
        n = sum(len(b["txs"]) for b in L.blocks)
        rows.append(dict(records=n, blocks=len(L.blocks), commit_tps=n / commit_s, audit_tps=n / audit_s,
                         commit_latency_ms_per_record=1000 * commit_s / n))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ correlated collusion
def betabinom_tail(n, k, p, rho):
    if rho <= 0:
        return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))
    a = p * (1 - rho) / rho
    b = (1 - p) * (1 - rho) / rho
    lB = lambda x, y: lgamma(x) + lgamma(y) - lgamma(x + y)
    return sum(comb(n, j) * exp(lB(j + a, n - j + b) - lB(a, b)) for j in range(k, n + 1))


def collusion_correlated(mc=2000, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    auths = [Authority(n) for n in NAMES]
    for rho in (0.0, 0.05, 0.1, 0.2, 0.5):
        for p in (0.05, 0.10, 0.20):
            for n in (4, 7):
                for k in range(1, n + 1):
                    rows.append(dict(n=n, k=k, p=p, rho=rho, analytic=betabinom_tail(n, k, p, rho)))
    # Monte Carlo through the real admission rule for n = 4
    for rho in (0.0, 0.2, 0.5):
        p = 0.10
        for k in (2, 3, 4):
            L = LandLedger(auths, k=k, proposer=auths[-1])
            admitted = 0
            for t in range(mc):
                if rho > 0:
                    pi = rng.beta(p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho)
                else:
                    pi = p
                compromised = [a for a in auths if rng.random() < pi]
                L.owner[t] = "victim"
                rec = make_record(f"f{t}", t, "victim", "attacker", "forged", "clear", 0.0, "m", "e", 0.0)
                d = record_digest(rec)
                ok, _ = L.submit(rec, {a.name: a.sign(d) for a in compromised})
                admitted += ok
            rows.append(dict(n=4, k=k, p=p, rho=rho, monte_carlo_ledger=admitted / mc, mc_trials=mc))
    return pd.DataFrame(rows)


# --------------------------------------------------------- replicated deployment
def replica_main(idx, inq, outq, auth_pubs_hex, proposer_pub_hex, k):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    pubs = {n: Ed25519PublicKey.from_public_bytes(bytes.fromhex(h)) for n, h in auth_pubs_hex.items()}
    ppub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(proposer_pub_hex))
    owner, seen, prev = {}, set(), "00" * 32
    while True:
        msg = inq.get()
        if msg is None:
            outq.put(("done", idx, prev))
            return
        blk = json.loads(msg)
        h = blk["header"]
        ok = h["prev"] == prev
        hh = H(canon(h))
        ok &= hh.hex() == blk["hash"] and verify_sig(ppub, bytes.fromhex(blk["sig"]), hh)
        ok &= merkle_root([record_digest(t["rec"]) for t in blk["txs"]]).hex() == h["root"]
        for t in blk["txs"]:
            r = t["rec"]
            d = record_digest(r)
            v = sum(1 for n, s in t["end"].items() if n in pubs and verify_sig(pubs[n], bytes.fromhex(s), d))
            cur = owner.get(r["parcel"], r["seller"])
            ok &= v >= k and r["tx_id"] not in seen and cur == r["seller"]
            owner[r["parcel"]] = r["buyer"]
            seen.add(r["tx_id"])
        if ok:
            prev = blk["hash"]
        outq.put(("ack" if ok else "nack", idx, h["height"]))


def replicated_experiment(n_replicas, total, block_size=256, k=3, seed=3):
    rng = random.Random(seed)
    auths = [Authority(n) for n in NAMES]
    leader = LandLedger(auths, k=k, proposer=auths[-1])
    pubs = {a.name: a.pk.public_bytes_raw().hex() for a in auths}
    ctx = mp.get_context("fork")
    outq = ctx.Queue()
    inqs = [ctx.Queue() for _ in range(n_replicas)]
    procs = [ctx.Process(target=replica_main, args=(i, inqs[i], outq, pubs, auths[-1].pk.public_bytes_raw().hex(), k))
             for i in range(n_replicas)]
    for p in procs:
        p.start()
    f = (n_replicas - 1) // 3
    quorum = n_replicas - f
    lat, t_start = [], time.perf_counter()
    owners, tx = {}, 0
    pending_acks = {}
    for b in range(total // block_size):
        t_b = time.perf_counter()
        for _ in range(block_size):
            p_ = rng.randrange(10 ** 6)
            seller = owners.get(p_, "genesis")
            if p_ not in leader.owner:
                leader.owner[p_] = seller
            buyer = commit(f"q{tx}", new_salt())
            rec = make_record(f"t{tx}", p_, seller, buyer, "d", "clear", 0.1, "m", "e", float(tx))
            d = record_digest(rec)
            ok, _ = leader.submit(rec, {a.name: a.sign(d) for a in auths[:k]})
            owners[p_] = buyer
            tx += 1
        blk = leader.seal(float(b))
        msg = json.dumps(blk)
        for q in inqs:
            q.put(msg)
        acks = 0
        while acks < quorum:
            kind, idx, height = outq.get()
            if height == b and kind == "ack":
                acks += 1
            elif height != b:
                pending_acks[height] = pending_acks.get(height, 0) + 1
            elif kind == "nack":
                raise RuntimeError("honest block rejected")
        lat.append(time.perf_counter() - t_b)
    elapsed = time.perf_counter() - t_start
    for q in inqs:
        q.put(None)
    heads = []
    done = 0
    while done < n_replicas:
        item = outq.get()
        if item[0] == "done":
            heads.append(item[2])
            done += 1
    for p in procs:
        p.join()
    consistent = all(h == leader.blocks[-1]["hash"] for h in heads)
    lat = np.array(lat) * 1000
    return dict(replicas=n_replicas, quorum=quorum, records=tx, block_size=block_size, k=k,
                throughput_tps=tx / elapsed, block_latency_ms_median=float(np.median(lat)),
                block_latency_ms_p95=float(np.percentile(lat, 95)),
                amortised_ms_per_record=float(np.median(lat)) / block_size,
                replicas_consistent=consistent)


if __name__ == "__main__":
    t0 = time.time()
    fp = false_positive_experiment()
    json.dump(fp, open(OUT / "ledger_false_positives.json", "w"), indent=2)
    print(fp, flush=True)
    cl = chain_length_experiment()
    cl.to_csv(OUT / "ledger_chain_length.csv", index=False)
    print(cl, flush=True)
    co = collusion_correlated()
    co.to_csv(OUT / "ledger_collusion_correlated.csv", index=False)
    print(co[(co.n == 4) & (co.p == 0.1)].round(5).to_string(), flush=True)
    rows = []
    for n_rep in (1, 4, 7):
        for total in (2_048, 8_192):
            rows.append(replicated_experiment(n_rep, total))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "ledger_replicated.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")
