from app.retrieval.hybrid_search import normalize_query


def test_query_normalization_removes_filler_and_domain_words():
    assert normalize_query("What are traits in Rust?") == "traits"
    assert (
        normalize_query("How do I declare a mutable variable in Rust?")
        == "declare mutable variable"
    )
    assert normalize_query("What is the difference between an array and a tuple?") == (
        "difference between array tuple"
    )


def test_query_normalization_keeps_code_tokens():
    assert normalize_query("How do I use the ? operator with Result?") == "use ? operator result"
    assert normalize_query("What does std::mem::swap do?") == "std::mem::swap"
    assert normalize_query("Rust") == "Rust"
