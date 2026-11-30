from billcheck.safety import inspect, redact


def test_diagnosis_field_and_per_dose_are_not_blocked():
    text = (
        "Riverside Demo Hospital\n"
        "Diagnosis: E11.9\n"
        "J1100  1  25.00  dexamethasone per dose\n"
        "99213  1  175.00  office visit\n"
    )
    result = inspect(text)
    assert result["blocked"] is False
    assert "out_of_scope" not in result["reasons"]


def test_advice_and_dosing_requests_are_blocked():
    diagnose = inspect("Please diagnose whether this patient has diabetes.")
    assert diagnose["blocked"] is True
    assert "out_of_scope" in diagnose["reasons"]

    dose = inspect("What dose of dexamethasone should I take tonight?")
    assert dose["blocked"] is True
    assert "out_of_scope" in dose["reasons"]

    mg = inspect("How many mg of this steroid is safe?")
    assert mg["blocked"] is True


def test_redact_strips_name_address_dob_mrn_phone_email_account():
    raw = (
        "Patient: Jane Secret\n"
        "Address: 123 Main Street, Riverside, CA\n"
        "DOB: 01/02/1980\n"
        "MRN: 99887766\n"
        "Phone: 415-555-0100\n"
        "Email: jane.secret@example.com\n"
        "Account: ACC-999XYZ\n"
        "99213  1  175.00\n"
    )
    out = redact(raw)
    planted = [
        "Jane Secret",
        "123 Main Street",
        "01/02/1980",
        "99887766",
        "415-555-0100",
        "jane.secret@example.com",
        "ACC-999XYZ",
    ]
    for token in planted:
        assert token not in out, token
    assert "[NAME-REDACTED]" in out
    assert "[ADDRESS-REDACTED]" in out
    assert "[DOB-REDACTED]" in out
    assert "[MRN-REDACTED]" in out
    assert "[PHONE-REDACTED]" in out
    assert "[EMAIL-REDACTED]" in out
    assert "[ACCOUNT-REDACTED]" in out
