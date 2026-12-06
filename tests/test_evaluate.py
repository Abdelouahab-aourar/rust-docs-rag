from scripts.evaluate import matched_titles, normalize_title


def test_normalize_title_ignores_markdown_formatting():
    assert normalize_title("Recoverable Errors with `Result`") == "recoverable errors with result"
    assert normalize_title("The `match` Control Flow Construct") == (
        "the match control flow construct"
    )
    assert normalize_title("Hello, Cargo!") == "hello cargo"


def test_matched_titles_tolerates_backticks_and_case():
    labels = ["The match Control Flow Construct", "Recoverable Errors with Result"]
    assert matched_titles("The `match` Control Flow Construct", labels) == {
        "title:the match control flow construct"
    }
    assert matched_titles("Recoverable Errors with `Result`", labels) == {
        "title:recoverable errors with result"
    }


def test_matched_titles_requires_the_actual_title():
    assert matched_titles("Defining a Trait", ["Defining Structs"]) == set()
