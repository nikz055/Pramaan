from pramaan.smoke import CASES, Case, check, verdict

KEY_VALUE = next(c for c in CASES if c.name == "key_value_json")
ABSTENTION = next(c for c in CASES if c.name == "abstention")


def test_check_passes_expected_answer():
    assert check(KEY_VALUE, '{"Units Consumed": "696", "Amount Payable": "Rs.4842"}') == []


def test_check_ignores_thousands_separators():
    assert check(KEY_VALUE, '{"units": 696, "amount": "Rs. 4,842"}') == []


def test_check_flags_missing_value_and_empty_answer():
    assert check(KEY_VALUE, '{"units": 696}') == ["missing '4842'"]
    assert "empty answer" in check(KEY_VALUE, "   ")


def test_abstention_fails_if_a_date_is_invented():
    assert check(ABSTENTION, "The field is present but blank.") == []
    assert check(ABSTENTION, "Date of birth: 12/05/1990") != []


def result(case, seconds, element=True, problems=()):
    return {"case": case, "seconds": seconds, "element": element, "problems": list(problems)}


def test_verdict_go_when_checks_pass_and_fast():
    v = verdict([result("a", 20), result("b", 40), result("c", 300, element=False)])
    assert v["go"] is True
    assert v["median_element_seconds"] == 30


def test_verdict_no_go_when_slow_or_failing():
    assert verdict([result("a", 90), result("b", 120)])["go"] is False
    assert verdict([result("a", 10, problems=["empty answer"])])["go"] is False


def test_optional_case_failure_does_not_block():
    optional = {**result("q", 5, element=False, problems=["missing 'yes'"]), "required": False}
    assert verdict([result("a", 10), optional])["go"] is True


def test_check_is_case_insensitive():
    question = next(c for c in CASES if c.name == "question")
    assert check(question, "Yes. Haemoglobin is 14.5 g/dL.") == []


def test_every_case_has_a_check():
    for case in CASES:
        assert isinstance(case, Case)
        assert case.must_contain or case.must_not_match
