from billcheck.extract import extract_regex
from billcheck.rules import evaluate_bill
from billcheck.synth import MLPGAN, gan_training_vectors, generate_bills


def test_planted_issues_are_recoverable():
    bills = generate_bills(n=15, seed=42)
    kinds = {b.issue for b in bills}
    assert {"clean", "high_price", "ptp", "mue", "duplicate"} <= kinds
    for item in bills:
        parsed = extract_regex(item.text)
        assert parsed.lines
        result = evaluate_bill(parsed)
        if item.issue == "clean":
            # a clean bill should generally not trip PTP/MUE; price flags stay possible if jitter is high
            assert not result["ptp"] and not result["mue"] and not result["duplicates"]
        elif item.issue == "ptp":
            assert result["ptp"]
        elif item.issue == "mue":
            assert result["mue"]
        elif item.issue == "duplicate":
            assert result["duplicates"]
        elif item.issue == "high_price":
            assert result["any_flagged"]


def test_mlp_gan_trains_and_generates():
    real = gan_training_vectors(n=40, seed=42)
    gan = MLPGAN(seed=42)
    losses = gan.train(real, steps=5, lr=0.01)
    assert len(losses) == 5
    fake = gan.generate(3)
    assert fake.shape == (3, 4)
