"""
Agent-based simulator of a land-registration system with realistic fraud typologies.

The simulator produces one row per registration event (deed) between 2015-01 and
2024-12. Parcels, persons and an ownership-transfer graph evolve over time so that
behavioural features (velocity, holding period, transfer cycles) are computed only
from information available *before* each event (no look-ahead leakage).

Fraud typologies (label `typology`):
    0 legitimate
    1 double_sale            same parcel sold twice while the first mutation is pending
    2 impersonation          seller identity impersonated (absentee / elderly owner)
    3 forged_poa             forged or stale power of attorney
    4 circular_flip          benami ring transfers with inflated consideration
    5 undervaluation         stamp-duty evasion through under-declared consideration
    6 encumbrance_conceal    mortgaged or disputed parcel sold as clear
    7 synthetic_identity     emergent typology (appears only from 2023): newly minted
                             buyer identities used to launder parcels

Fraudsters adapt over time: a sophistication variable s(t) in [0,1] (mean 0.29 in 2015 to 0.53 in 2024) grows with the
year and pulls each fraud's feature signature towards the legitimate distribution.
A fraction of frauds is never discovered (label noise: recorded as legitimate).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from collections import defaultdict, deque

TYPOLOGIES = {
    0: "legitimate",
    1: "double_sale",
    2: "impersonation",
    3: "forged_poa",
    4: "circular_flip",
    5: "undervaluation",
    6: "encumbrance_conceal",
    7: "synthetic_identity",
}

FEATURES = [
    # identity
    "biometric_score", "doc_score", "buyer_id_age_days",
    # authority
    "poa_used", "poa_age_days", "owner_absentee",
    # valuation
    "consideration_ratio", "stamp_ratio", "deed_sale", "deed_gift",
    # velocity
    "log_days_since_parcel_deed", "parcel_deeds_24m", "seller_deeds_90d",
    "buyer_deeds_90d", "log_seller_holding_days",
    # network
    "cycle_3hop", "pair_repeat",
    # encumbrance / legal
    "ec_clear", "ec_not_fetched", "ec_crosscheck_mismatch", "lis_pendens",
    # registry consistency
    "owner_record_match", "mutation_pending", "seller_prior_deed_same_parcel",
    # approvals and context
    "gov_approval", "log_area", "district_risk", "land_use_agri",
]

FEATURE_GROUPS = {
    "Identity": ["biometric_score", "doc_score", "buyer_id_age_days"],
    "Authority (PoA)": ["poa_used", "poa_age_days", "owner_absentee"],
    "Valuation": ["consideration_ratio", "stamp_ratio", "deed_sale", "deed_gift"],
    "Velocity": ["log_days_since_parcel_deed", "parcel_deeds_24m", "seller_deeds_90d",
                 "buyer_deeds_90d", "log_seller_holding_days"],
    "Network": ["cycle_3hop", "pair_repeat"],
    "Encumbrance/legal": ["ec_clear", "ec_not_fetched", "ec_crosscheck_mismatch", "lis_pendens"],
    "Registry consistency": ["owner_record_match", "mutation_pending", "seller_prior_deed_same_parcel"],
    "Context/approval": ["gov_approval", "log_area", "district_risk", "land_use_agri"],
}


def _beta(rng, a, b):
    return float(rng.beta(a, b))


def _mix(legit_value, fraud_value, s):
    """Sophistication s pulls a fraud feature towards its legitimate value."""
    return (1.0 - s) * fraud_value + s * legit_value


class LandRegistrySimulator:
    def __init__(self, seed: int = 0, n_parcels: int = 18000, n_persons: int = 30000,
                 legit_per_month: int = 700, fraud_rate: float = 0.03,
                 start_year: int = 2015, end_year: int = 2024,
                 undiscovered_fraud: float = 0.03, emergent_from: int = 2023,
                 soph_slope: float = 0.40, mutation_lag_mean: float = 45.0):
        self.rng = np.random.default_rng(seed)
        self.n_parcels, self.n_persons = n_parcels, n_persons
        self.legit_per_month, self.fraud_rate = legit_per_month, fraud_rate
        self.start_year, self.end_year = start_year, end_year
        self.undiscovered_fraud = undiscovered_fraud
        self.emergent_from = emergent_from
        self.soph_slope = soph_slope
        self.mutation_lag_mean = mutation_lag_mean
        self._init_world()

    # ------------------------------------------------------------------ world
    def _init_world(self):
        r = self.rng
        P, M = self.n_parcels, self.n_persons
        self.district = r.integers(0, 12, P)
        self.district_risk_true = r.uniform(0.5, 1.5, 12)         # latent fraud propensity
        # observable district risk = noisy historical estimate
        self.district_risk_obs = self.district_risk_true + r.normal(0, 0.15, 12)
        self.land_use = r.choice(3, P, p=[0.45, 0.4, 0.15])         # 0 agri, 1 res, 2 comm
        self.area = np.exp(r.normal(6.0, 0.9, P))                   # m^2
        self.owner = r.integers(0, M, P)
        self.owner_since = r.integers(-3650, 0, P).astype(float)    # days relative to t0
        self.encumbered = r.random(P) < 0.10
        self.dispute = r.random(P) < 0.02
        self.mutation_pending_until = np.full(P, -1e9)
        self.last_deed_day = np.full(P, -1e9)
        self.last_deed_seller = np.full(P, -1)
        self.parcel_deed_days = defaultdict(deque)
        # persons
        self.absentee = r.random(M) < 0.08
        self.id_created = r.integers(-8000, -400, M).astype(float)
        # benami rings: 40 groups of 6 colluding persons, each seeded with parcels
        ring_members = r.choice(M, 90, replace=False)
        self.rings = ring_members.reshape(15, 6)
        self.ring_of = {int(pid): g for g in range(15) for pid in self.rings[g]}
        self.ring = np.zeros(M, bool)
        self.ring[ring_members] = True
        self.ring_ids = ring_members
        seed_parcels = r.choice(P, 90, replace=False)
        self.owner[seed_parcels] = ring_members
        # revenue (mutation) record: lags the registered owner
        self.revenue_owner = self.owner.copy()
        self.pending_owner = np.full(P, -1)
        self.person_deed_days = defaultdict(deque)
        self.next_person = M
        # recent transfer graph: seller -> {buyer: last_day}
        self.out_edges = defaultdict(dict)
        self.pair_count = defaultdict(int)

    def _new_person(self, day, absentee=False):
        pid = self.next_person
        self.next_person += 1
        self.absentee = np.append(self.absentee, absentee)
        self.id_created = np.append(self.id_created, day - self.rng.integers(1, 60))
        self.ring = np.append(self.ring, False)
        return pid

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _count_recent(dq: deque, day: float, window: float) -> int:
        while dq and dq[0] < day - 730:
            dq.popleft()
        return sum(1 for d in dq if d >= day - window)

    def _path_within(self, src, dst, day, hops=3, window=1095):
        """Is there a transfer path src -> ... -> dst of <= hops edges in the window?"""
        frontier, seen = {src}, {src}
        for _ in range(hops):
            nxt = set()
            for u in frontier:
                for v, d in self.out_edges[u].items():
                    if d >= day - window and v not in seen:
                        if v == dst:
                            return 1
                        seen.add(v)
                        nxt.add(v)
            frontier = nxt
            if not frontier:
                break
        return 0

    def _sophistication(self, year):
        # fraudsters learn: Beta mean (2+6m)/10 rises from ~0.29 (2015) to ~0.53 (2024)
        frac = (year - self.start_year) / max(1, self.end_year - self.start_year)
        m = 0.15 + self.soph_slope * frac
        return float(np.clip(self.rng.beta(2 + 6 * m, 2 + 6 * (1 - m)), 0, 0.95))

    # ----------------------------------------------------------- generation
    def simulate(self) -> pd.DataFrame:
        r = self.rng
        rows = []
        months = (self.end_year - self.start_year + 1) * 12
        for m in range(months):
            year = self.start_year + m // 12
            n_legit = r.poisson(self.legit_per_month)
            n_fraud = r.poisson(self.legit_per_month * self.fraud_rate / (1 - self.fraud_rate))
            kinds = [0] * n_legit + list(self._draw_typologies(n_fraud, year))
            r.shuffle(kinds)
            days = np.sort(m * 30.4 + r.uniform(0, 30.4, len(kinds)))
            for day, k in zip(days, kinds):
                row = self._event(k, float(day), year)
                if row is not None:
                    rows.append(row)
        df = pd.DataFrame(rows)
        df["is_fraud_true"] = (df["typology"] > 0).astype(int)
        hidden = (df["is_fraud_true"] == 1) & (r.random(len(df)) < self.undiscovered_fraud)
        df["label"] = df["is_fraud_true"].where(~hidden, 0)
        return df.reset_index(drop=True)

    def _draw_typologies(self, n, year):
        base = np.array([0.20, 0.17, 0.15, 0.10, 0.23, 0.15])  # typologies 1..6
        ks = list(self.rng.choice(np.arange(1, 7), n, p=base / base.sum()))
        if year >= self.emergent_from:   # emergent typology replaces ~25% of frauds
            ks = [7 if self.rng.random() < 0.25 else k for k in ks]
        return ks

    def _event(self, k, day, year):
        r = self.rng
        s = self._sophistication(year) if k > 0 else 0.0
        rectification = False
        # apply completed mutations to the revenue record

        # --- pick parcel / parties -----------------------------------------
        if k == 1:      # double sale: a parcel sold recently whose mutation is pending
            cand = np.flatnonzero((self.mutation_pending_until > day) &
                                  (self.last_deed_day > day - 120))
            if len(cand) == 0:
                return None
            p = int(r.choice(cand))
            seller = int(self.last_deed_seller[p])     # the *previous* owner sells again
        elif k == 6:
            cand = np.flatnonzero(self.encumbered | self.dispute)
            p = int(r.choice(cand))
            seller = int(self.owner[p])
        elif k in (2, 3):
            cand = np.flatnonzero(self.absentee[self.owner])
            p = int(r.choice(cand))
            seller = int(self.owner[p])
        elif k == 4:
            ringp = np.flatnonzero(np.isin(self.owner, self.ring_ids))
            p = int(r.choice(ringp)) if len(ringp) and r.random() < 0.9 else int(r.integers(self.n_parcels))
            seller = int(self.owner[p])
        elif k == 0 and r.random() < 0.012:
            # legitimate rectification / supplementary deed by the same seller on a
            # recently registered parcel (looks superficially like a double sale)
            cand = np.flatnonzero(self.last_deed_day > day - 200)
            if len(cand) == 0:
                return None
            p = int(r.choice(cand))
            seller = int(self.last_deed_seller[p])
            rectification = True
        else:
            p = int(r.integers(self.n_parcels))
            seller = int(self.owner[p])

        if k == 4:
            g = self.ring_of.get(seller)
            if g is None:
                g = int(r.integers(len(self.rings)))
            mates = [int(x) for x in self.rings[g] if int(x) != seller]
            buyer = int(r.choice(mates))
        elif k == 7:
            buyer = self._new_person(day)
        elif k in (2, 3) and r.random() < 0.5:
            buyer = self._new_person(day)
        else:
            buyer = int(r.integers(self.n_persons))
            if r.random() < 0.04:                      # legit first-time registrants
                buyer = self._new_person(day)

        if self.pending_owner[p] >= 0 and self.mutation_pending_until[p] <= day:
            self.revenue_owner[p] = self.pending_owner[p]
            self.pending_owner[p] = -1

        # --- features computed from the past only -----------------------------
        dq_p = self.parcel_deed_days[p]
        parcel_deeds_24m = self._count_recent(dq_p, day, 730)
        days_since = day - self.last_deed_day[p]
        seller_deeds_90d = self._count_recent(self.person_deed_days[seller], day, 90)
        buyer_deeds_90d = self._count_recent(self.person_deed_days[buyer], day, 90)
        holding = day - self.owner_since[p]
        cycle = self._path_within(buyer, seller, day)
        pair_repeat = int(self.pair_count[(seller, buyer)] > 0 or self.pair_count[(buyer, seller)] > 0)
        owner_match = int(self.revenue_owner[p] == seller)
        mutation_pending = int(self.mutation_pending_until[p] > day)
        seller_prior_same = int(self.last_deed_seller[p] == seller and days_since < 365)
        absentee = int(self.absentee[seller]) if seller < len(self.absentee) else 0
        buyer_id_age = day - self.id_created[buyer]

        # legitimate baselines
        deed = r.choice(3, p=[0.80, 0.12, 0.08])          # sale, gift, partition/inheritance
        if rectification:
            deed = 2
        cons = float(np.exp(r.normal(0.12, 0.18))) if deed == 0 else float(r.uniform(0, 0.05))
        stamp = float(np.clip(r.normal(1.0, 0.02), 0.9, 1.1)) if deed == 0 else float(r.uniform(0.95, 1.05))
        poa = int(r.random() < (0.40 if absentee else 0.05))
        poa_age = float(r.uniform(30, 1500)) if poa else 0.0
        bio = _beta(r, 30, 2)
        doc = _beta(r, 20, 2)
        if self.encumbered[p]:
            ec_clear = 0
            ec_nf = int(r.random() < 0.05)
        else:
            ec_clear = int(r.random() > 0.05)
            ec_nf = 1 - ec_clear
        ec_mismatch = int(r.random() < 0.01)
        lis = int(self.dispute[p] and r.random() < 0.15)    # legit sale with disclosed dispute (rare)
        ga = r.choice([1, 0, -1], p=[0.90, 0.09, 0.01])

        # --- typology-specific perturbations ------------------------------------
        if k == 1:
            deed = 0
            cons = _mix(cons, float(np.exp(r.normal(-0.1, 0.25))), s)
        elif k == 2:
            bio = _mix(bio, _beta(r, 6, 3), s)
            doc = _mix(doc, _beta(r, 8, 4), s)
            cons = _mix(cons, float(np.exp(r.normal(-0.35, 0.25))), s)
            deed = 0
        elif k == 3:
            poa = 1
            poa_age = float(r.uniform(3650, 7000)) if r.random() < 0.5 else float(r.uniform(1, 30))
            poa_age = _mix(float(r.uniform(30, 1500)), poa_age, s)
            doc = _mix(doc, _beta(r, 9, 4), s)
            deed = 0
        elif k == 4:
            deed = 0
            cons = _mix(cons, float(np.exp(r.normal(0.8, 0.3))), s)
        elif k == 5:
            deed = 0
            cons = _mix(cons, float(r.uniform(0.3, 0.7)), s)
            stamp = _mix(stamp, float(r.uniform(0.3, 0.8)), s)
        elif k == 6:
            deed = 0
            if r.random() < (1 - s):
                ec_clear, ec_nf = 0, 1
            else:                                   # forged clear EC
                ec_clear, ec_nf = 1, 0
            ec_mismatch = int(r.random() < 0.6 * (1 - s) + 0.1)
            lis = int(self.dispute[p] and r.random() < 0.6)
        elif k == 7:
            deed = 0
            cons = _mix(cons, float(np.exp(r.normal(0.45, 0.25))), s)
            bio = _mix(bio, _beta(r, 14, 3), s)
        if k > 0:
            pr = np.clip(np.array([0.75 + 0.15 * s, 0.20 - 0.11 * s, 0.05 - 0.04 * s]), 1e-6, 1)
            ga = r.choice([1, 0, -1], p=pr / pr.sum())

        row = dict(
            day=day, year=year, parcel=p, seller=seller, buyer=buyer, typology=k,
            biometric_score=bio, doc_score=doc, buyer_id_age_days=min(buyer_id_age, 9000.0),
            poa_used=poa, poa_age_days=poa_age, owner_absentee=absentee,
            consideration_ratio=cons, stamp_ratio=stamp,
            deed_sale=int(deed == 0), deed_gift=int(deed == 1),
            log_days_since_parcel_deed=float(np.log1p(min(max(days_since, 0), 20000))),
            parcel_deeds_24m=parcel_deeds_24m, seller_deeds_90d=seller_deeds_90d,
            buyer_deeds_90d=buyer_deeds_90d,
            log_seller_holding_days=float(np.log1p(min(max(holding, 0), 20000))),
            cycle_3hop=cycle, pair_repeat=pair_repeat,
            ec_clear=ec_clear, ec_not_fetched=ec_nf, ec_crosscheck_mismatch=ec_mismatch,
            lis_pendens=lis, owner_record_match=owner_match, mutation_pending=mutation_pending,
            seller_prior_deed_same_parcel=seller_prior_same, gov_approval=int(ga),
            log_area=float(np.log(self.area[p])),
            district_risk=float(self.district_risk_obs[self.district[p]]),
            land_use_agri=int(self.land_use[p] == 0),
        )

        # --- state transition ---------------------------------------------------
        self.parcel_deed_days[p].append(day)
        self.person_deed_days[seller].append(day)
        self.person_deed_days[buyer].append(day)
        self.out_edges[seller][buyer] = day
        self.pair_count[(seller, buyer)] += 1
        self.last_deed_day[p] = day
        self.last_deed_seller[p] = seller
        if k != 1 and not rectification:
            self.mutation_pending_until[p] = day + r.exponential(self.mutation_lag_mean)   # revenue-record lag
        if k != 1 and not rectification:  # double sale / rectification keep the owner
            if self.pending_owner[p] >= 0:   # earlier mutation completes first
                self.revenue_owner[p] = self.pending_owner[p]
            self.pending_owner[p] = buyer
            self.owner[p] = buyer
            self.owner_since[p] = day
        if r.random() < 0.02:
            self.encumbered[p] = not self.encumbered[p]
        return row


def generate(seed: int = 0, **kw) -> pd.DataFrame:
    return LandRegistrySimulator(seed=seed, **kw).simulate()


if __name__ == "__main__":
    df = generate(0)
    print(df.shape, df.label.mean())
    print(df.groupby("year").typology.apply(lambda s: (s > 0).mean()))
    print(df.typology.map(TYPOLOGIES).value_counts())
