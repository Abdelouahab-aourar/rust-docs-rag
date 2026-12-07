from app.config import Settings
from app.generation.chat_service import (
    NO_ANSWER_MESSAGE,
    SYSTEM_PROMPT,
    ChatService,
)
from app.models.schemas import ChatMessage, ChatRequest, SearchHit


def make_hit(index: int) -> SearchHit:
    return SearchHit(
        chunk_id=f"00000000-0000-0000-0000-00000000000{index}",
        text=f"Documentation body {index}.",
        title=f"Title {index}",
        url=f"https://doc.rust-lang.org/book/ch0{index}.html#section-{index}",
        source_type="book",
        section=f"Section {index}",
        doc_id=f"ch0{index}.md",
        score=0.5,
    )


def test_context_is_numbered_and_links_sources():
    service = ChatService(Settings(), None, None)  # type: ignore[arg-type]
    context, used = service.build_context([make_hit(1), make_hit(2)], max_chars=10_000)

    assert "[1] Title 1" in context
    assert "[2] Title 2" in context
    assert "Source: https://doc.rust-lang.org/book/ch01.html#section-1" in context
    assert len(used) == 2


def test_citations_only_include_cited_chunks():
    service = ChatService(Settings(), None, None)  # type: ignore[arg-type]
    citations = service.build_citations([make_hit(1), make_hit(2)])

    selected = service.cited_citations("Use ownership [2].", citations)
    assert [citation.index for citation in selected] == [2]

    fallback = service.cited_citations("No citation here.", citations)
    assert [citation.index for citation in fallback] == [1, 2]


def test_diversify_caps_chunks_per_page():
    def hit(index: int, url: str) -> SearchHit:
        return SearchHit(
            chunk_id=f"chunk-{index}",
            text=f"body {index}",
            title=f"Title {index}",
            url=url,
            source_type="book",
            doc_id="ch01.md",
            score=1.0,
        )

    hits = [
        hit(1, "https://example.com/ch01.html#one"),
        hit(2, "https://example.com/ch01.html#two"),
        hit(3, "https://example.com/ch01.html#three"),
        hit(4, "https://example.com/ch02.html#one"),
    ]

    selected = ChatService.diversify(hits, max_per_url=2)

    assert [item.chunk_id for item in selected] == ["chunk-1", "chunk-2", "chunk-4"]


def test_refusal_returns_no_citations():
    service = ChatService(Settings(), None, None)  # type: ignore[arg-type]
    citations = service.build_citations([make_hit(1), make_hit(2)])

    assert service.final_citations(NO_ANSWER_MESSAGE, citations) == []


def test_grounded_answer_without_markers_keeps_all_citations():
    service = ChatService(Settings(), None, None)  # type: ignore[arg-type]
    citations = service.build_citations([make_hit(1), make_hit(2)])

    final = service.final_citations("Use ownership rules.", citations)

    assert [citation.index for citation in final] == [1, 2]


def test_no_answer_prompt_uses_exact_sentence():
    assert NO_ANSWER_MESSAGE in SYSTEM_PROMPT
    assert "only" in SYSTEM_PROMPT.lower()


def test_short_followup_reuses_previous_question():
    request = ChatRequest(
        message="What about mutable ones?",
        history=[
            ChatMessage(role="user", content="How do I declare a variable?"),
            ChatMessage(role="assistant", content="Use let [1]."),
        ],
    )
    query = ChatService.retrieval_query(request)
    assert "How do I declare a variable?" in query
    assert "What about mutable ones?" in query


def test_long_question_is_not_rewritten():
    request = ChatRequest(
        message="How do I iterate over a vector and mutate every element in place?",
        history=[ChatMessage(role="user", content="Unrelated earlier question")],
    )
    assert ChatService.retrieval_query(request) == request.message
