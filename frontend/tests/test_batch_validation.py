import pytest

from frontend.batch_validation import parse_batch_csv


def test_accepts_documented_aliases_and_normalizes_profiles() -> None:
    profiles = parse_batch_csv(
        b"Usage_Hours,Support_Tickets,Tenure_Months\n75,2,36\n15,10,8\n"
    )

    assert list(profiles.columns) == ["v1", "v2", "v3"]
    assert profiles.to_dict("records") == [
        {"v1": 75.0, "v2": 2.0, "v3": 36.0},
        {"v1": 15.0, "v2": 10.0, "v3": 8.0},
    ]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"usage_hours,support_tickets\n1,2\n", "missing columns: v3"),
        (b"v1,v2,v3\n1,2\n", "must be a finite number"),
        (b"v1,v2,v3\n101,2,3\n", "must be between 0 and 100"),
        (b"v1,v2,v3\n10,1.5,3\n", "support tickets must be a whole number"),
    ],
)
def test_rejects_invalid_profiles_before_analysis(contents: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_batch_csv(contents)


def test_rejects_more_than_twenty_profiles() -> None:
    rows = "".join("1,2,3\n" for _ in range(21))
    with pytest.raises(ValueError, match="more than the 20 row limit"):
        parse_batch_csv(f"v1,v2,v3\n{rows}".encode())


def test_rejects_files_over_two_megabytes() -> None:
    with pytest.raises(ValueError, match="larger than the 2 MB limit"):
        parse_batch_csv(b"x" * (2 * 1024 * 1024 + 1))


def test_rejects_duplicate_aliases_for_a_required_field() -> None:
    with pytest.raises(ValueError, match="more than one column"):
        parse_batch_csv(b"v1,usage,v2,v3\n1,2,3,4\n")
