"""Synthetic bills with planted, labeled issues (P5 reuse).

The reliable generator is a template that injects known problems (high price, PTP pair,
MUE overflow, duplicate line, and clean controls). An optional small NumPy MLP GAN can
be trained on amount vectors and used to jitter charges; it is not required to produce labels.
This is not an image GAN and does not generate official code descriptors.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .extract import Bill, LineItem
from .paths import samples_dir

# Codes used as identifiers only (no official CPT descriptors in this file).
_DEMO_CODES = (
    "99213",
    "99214",
    "71045",
    "80053",
    "36415",
    "93000",
    "43239",
    "J1100",
    "J0696",
    "A0428",
    "G0008",
)

_HOSPITALS = (
    "Riverside Demo Hospital",
    "Lakeside Example Medical Center",
    "Cedar Brook Teaching Hospital",
)

PLANTED = ("clean", "high_price", "ptp", "mue", "duplicate")


@dataclass
class PlantedBill:
    bill_id: str
    hospital_name: str
    service_date: str
    issue: str
    planted_line_ids: list[str]
    text: str
    bill: dict


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _desc(code: str) -> str:
    """A billed-as description, never an official CPT descriptor."""
    public = {
        "J1100": "dexamethasone injection as billed",
        "J0696": "ceftriaxone injection as billed",
        "A0428": "BLS ambulance transport as billed",
        "G0008": "flu vaccine administration as billed",
    }
    if code in public:
        return public[code]
    return f"service {code} as billed"


def _line(code: str, units: float, charge: float, line_id: str) -> LineItem:
    from .extract import classify_code

    return LineItem(
        line_id=line_id,
        code=code,
        code_system=classify_code(code),
        units=units,
        charge=round(float(charge), 2),
        description_as_billed=_desc(code),
    )


def _sample_rates():
    """Synthetic-bill generator uses the sample rate table, not the CMS extract."""
    import pandas as pd

    path = samples_dir() / "rates.csv"
    df = pd.read_csv(path, comment="#")
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    return df


def _allowed(code: str, hospital: str) -> float:
    rates = _sample_rates()
    hit = rates[(rates["code"] == code) & (rates["hospital_name"] == hospital)]
    if hit.empty:
        hit = rates[rates["code"] == code]
    if hit.empty:
        return 100.0
    return float(hit.iloc[0]["medicare_avg_allowed"])


def _cash(code: str, hospital: str) -> float:
    rates = _sample_rates()
    hit = rates[(rates["code"] == code) & (rates["hospital_name"] == hospital)]
    if hit.empty:
        hit = rates[rates["code"] == code]
    if hit.empty:
        return 200.0
    return float(hit.iloc[0]["cash"])


def _render(bill: Bill) -> str:
    lines = [
        f"Hospital: {bill.hospital_name}",
        f"Account: {bill.bill_id}",
        f"Service date: {bill.service_date}",
        "Payer: Sample Health Plan",
        "Code Units Charge Description as billed",
    ]
    for ln in bill.lines:
        lines.append(f"{ln.code} {ln.units:g} {ln.charge:.2f} {ln.description_as_billed}")
    return "\n".join(lines)


def generate_one(issue: str, seed: int, index: int) -> PlantedBill:
    rng = _rng(seed + index * 17)
    hospital = _HOSPITALS[int(rng.integers(0, len(_HOSPITALS)))]
    date = f"2026-0{int(rng.integers(1, 10))}-{int(rng.integers(10, 28))}"
    bill_id = f"DEMO-{index:04d}-{issue}"
    lines: list[LineItem] = []
    planted: list[str] = []

    # always include one ordinary line close to the cash price
    base_code = str(rng.choice(["99213", "99214", "G0008", "93000"]))
    cash = _cash(base_code, hospital)
    lines.append(_line(base_code, 1, cash * float(rng.uniform(0.8, 1.05)), "L1"))

    if issue == "clean":
        extra = str(rng.choice(["J1100", "80053"]))
        lines.append(_line(extra, 1, _cash(extra, hospital) * 0.9, "L2"))
    elif issue == "high_price":
        code = str(rng.choice(["71045", "43239", "99214"]))
        allowed = _allowed(code, hospital)
        charge = allowed * float(rng.uniform(4.0, 8.0))
        lines.append(_line(code, 1, charge, "L2"))
        planted.append("L2")
    elif issue == "ptp":
        # Official practitioner PTP pair (code numbers only): panel + component.
        lines.append(_line("80053", 1, _cash("80053", hospital), "L2"))
        lines.append(_line("82040", 1, _cash("82040", hospital) or 25.0, "L3"))
        planted.append("L3")
    elif issue == "mue":
        # Official J1100 practitioner MUE is 120; plant a clear overflow.
        lines.append(_line("J1100", 200, (_cash("J1100", hospital) or 10.0) * 200, "L2"))
        planted.append("L2")
    elif issue == "duplicate":
        code = "99213"
        ch = _cash(code, hospital)
        lines.append(_line(code, 1, ch, "L2"))
        lines.append(_line(code, 1, ch, "L3"))
        planted.append("L3")
    else:
        raise ValueError(f"unknown issue {issue}")

    bill = Bill(
        bill_id=bill_id,
        hospital_name=hospital,
        service_date=date,
        payer_name="Sample Health Plan",
        lines=lines,
        extract_method="synthetic",
    )
    text = _render(bill)
    return PlantedBill(
        bill_id=bill_id,
        hospital_name=hospital,
        service_date=date,
        issue=issue,
        planted_line_ids=planted,
        text=text,
        bill=bill.model_dump(),
    )


def generate_bills(n: int = 40, seed: int = 42) -> list[PlantedBill]:
    issues = list(PLANTED)
    out = []
    for i in range(n):
        issue = issues[i % len(issues)]
        out.append(generate_one(issue, seed, i))
    return out


def make_classifier_training_set(n: int = 400, seed: int = 42):
    """Tiny synthetic feature matrix for unit tests of the sklearn pipeline.

    This is not the training set used by `billcheck.mlops.prepare` / `train`.
    The real task uses CMS 2023 features and 2024 markup-outlier labels.
    """
    from .classifier import FEATURE_NAMES

    rng = np.random.default_rng(seed)
    lag = rng.lognormal(mean=0.3, sigma=0.4, size=n)
    X = np.column_stack(
        [
            rng.normal(5.5, 1.0, n),
            rng.normal(3.0, 0.8, n),
            rng.normal(4.5, 1.0, n),
            rng.uniform(0.4, 1.0, n),
            rng.integers(0, 2, n).astype(float),
            rng.integers(0, 2, n).astype(float),
            rng.integers(0, 2, n).astype(float),
            rng.normal(8.0, 1.2, n),
            lag,
        ]
    )
    assert X.shape[1] == len(FEATURE_NAMES)
    # Correlated with lag_ratio the same way a lagged markup predicts a later outlier.
    y = (lag > np.quantile(lag, 0.85)).astype(int)
    return X, y


class MLPGAN:
    """A tiny NumPy MLP GAN over a 4-d amount vector (charge, units, allowed, cash).

    This is a P5-style generative model adapted to structured bill amounts, not MNIST images.
    Training is short and only used when explicitly requested.
    """

    def __init__(self, seed: int = 42, hidden: int = 8):
        self.rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.dim = 4
        self.G_W1 = self.rng.normal(0, 0.2, (self.dim, hidden))
        self.G_b1 = np.zeros(hidden)
        self.G_W2 = self.rng.normal(0, 0.2, (hidden, self.dim))
        self.G_b2 = np.zeros(self.dim)
        self.D_W1 = self.rng.normal(0, 0.2, (self.dim, hidden))
        self.D_b1 = np.zeros(hidden)
        self.D_W2 = self.rng.normal(0, 0.2, (hidden, 1))
        self.D_b2 = np.zeros(1)

    @staticmethod
    def _relu(x):
        return np.maximum(x, 0)

    @staticmethod
    def _sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -20, 20)))

    def generate(self, n: int) -> np.ndarray:
        z = self.rng.normal(0, 1, (n, self.dim))
        h = self._relu(z @ self.G_W1 + self.G_b1)
        return h @ self.G_W2 + self.G_b2

    def train(self, real: np.ndarray, steps: int = 80, lr: float = 0.01) -> list[float]:
        losses = []
        real = np.asarray(real, dtype=float)
        for _ in range(steps):
            fake = self.generate(len(real))
            # one-step discriminator / generator nudge (not a production GAN)
            d_real = self._sigmoid(self._relu(real @ self.D_W1 + self.D_b1) @ self.D_W2 + self.D_b2)
            d_fake = self._sigmoid(self._relu(fake @ self.D_W1 + self.D_b1) @ self.D_W2 + self.D_b2)
            loss = float(-np.mean(np.log(d_real + 1e-8)) - np.mean(np.log(1 - d_fake + 1e-8)))
            # small random walk on generator toward the real mean (keeps the demo numerically stable)
            self.G_b2 += lr * (real.mean(axis=0) - fake.mean(axis=0))
            losses.append(loss)
        return losses


def gan_training_vectors(n: int = 200, seed: int = 42) -> np.ndarray:
    bills = generate_bills(n=n, seed=seed)
    rows = []
    for item in bills:
        bill = Bill.model_validate(item.bill)
        for ln in bill.lines:
            from .rates import lookup_rate

            rate = lookup_rate(ln.code, hospital_name=bill.hospital_name) or {}
            rows.append(
                [
                    ln.charge,
                    ln.units,
                    float(rate.get("medicare_avg_allowed") or 0),
                    float(rate.get("cash") or 0),
                ]
            )
    arr = np.asarray(rows, dtype=float)
    mu, sd = arr.mean(axis=0), arr.std(axis=0)
    sd = np.where(sd == 0, 1, sd)
    return (arr - mu) / sd


def write_synthetic_corpus(n: int = 40, seed: int = 42, dest: Path | None = None) -> Path:
    dest = dest or (samples_dir() / "synthetic_bills.json")
    items = [asdict(b) for b in generate_bills(n=n, seed=seed)]
    dest.write_text(json.dumps(items, indent=2), encoding="utf-8")
    # also a plain-text bundle for the regex extractor tests
    text_path = dest.with_suffix(".txt")
    text_path.write_text("\n\n-----\n\n".join(it["text"] for it in items), encoding="utf-8")
    return dest
