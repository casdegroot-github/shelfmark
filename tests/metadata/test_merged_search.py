import pytest

from shelfmark.metadata_providers import (
    BookMetadata,
    MetadataProvider,
    MetadataSearchOptions,
    SearchResult,
)
from shelfmark.metadata_providers.merged import MergedProvider

_DISPLAY_NAMES = {"alpha": "Alpha", "beta": "Beta", "gamma": "Gamma"}


class _FakeProvider(MetadataProvider):
    requires_auth = False

    def __init__(self, name, *pages, available=True, fails=False):
        self.name = name
        self.display_name = _DISPLAY_NAMES[name]
        self.pages = [list(page) for page in pages]
        self.available = available
        self.fails = fails

    def is_available(self):
        return self.available

    def search(self, options):
        if self.fails:
            raise RuntimeError("provider down")
        index = options.page - 1
        return self.pages[index] if index < len(self.pages) else []

    def search_paginated(self, options):
        books = self.search(options)
        return SearchResult(books=books, page=options.page, has_more=options.page < len(self.pages))

    def get_book(self, book_id):
        return None

    def search_by_isbn(self, isbn):
        return None


def _book(provider, provider_id, title, authors=("Jane Austen",), **extra):
    return BookMetadata(
        provider=provider,
        provider_id=provider_id,
        title=title,
        provider_display_name=_DISPLAY_NAMES[provider],
        authors=list(authors),
        **extra,
    )


@pytest.fixture
def providers(monkeypatch):
    """Install fake enabled providers, in priority order, for MergedProvider to find."""
    installed: dict[str, _FakeProvider] = {}

    def install(*fakes):
        installed.update({fake.name: fake for fake in fakes})

    monkeypatch.setattr(
        "shelfmark.metadata_providers.merged.get_enabled_providers",
        lambda: ["merged", *installed],
    )
    monkeypatch.setattr(
        "shelfmark.metadata_providers.merged.get_provider",
        lambda name, **_kwargs: installed[name],
    )
    return install


def _search(query="", page=1):
    return MergedProvider().search_paginated(MetadataSearchOptions(query=query, page=page))


def _ids(result):
    return [book.provider_id for book in result.books]


def test_same_book_written_differently_is_one_result_with_both_sources(providers):
    providers(
        _FakeProvider(
            "alpha",
            [_book("alpha", "a-1", "Persuasion", subtitle="A Novel", series_name="Collected")],
        ),
        _FakeProvider(
            "beta",
            [
                _book(
                    "beta",
                    "b-1",
                    "Persuasion: a novel",
                    authors=("Austen, J.",),
                    language="en",
                    isbn_13="9780141439686",
                )
            ],
        ),
    )

    [book] = _search().books

    assert (book.provider, book.provider_id) == ("alpha", "a-1")
    assert book.provider_display_name == "Alpha, Beta"
    assert book.series_name == "Collected"
    assert (book.language, book.isbn_13) == ("en", "9780141439686")


def test_shared_isbn_merges_differently_titled_results(providers):
    providers(
        _FakeProvider("alpha", [_book("alpha", "a-1", "Emma", isbn_10="0141439580")]),
        _FakeProvider("beta", [_book("beta", "b-1", "Emma (Annotated)", isbn_13="9780141439587")]),
    )

    assert len(_search().books) == 1


@pytest.mark.parametrize(
    ("left", "right"),
    [
        # Two books of one series under a shared main title
        (
            ("Chronicles: The First Book", "Ann Writer"),
            ("Chronicles: The Second Book", "Ann Writer"),
        ),
        # Same title, same surname, different author
        (("Collected Stories", "Ann Writer"), ("Collected Stories", "Bob Writer")),
    ],
)
def test_lookalikes_that_are_different_books_stay_apart(providers, left, right):
    providers(
        _FakeProvider("alpha", [_book("alpha", "a-1", left[0], authors=(left[1],))]),
        _FakeProvider("beta", [_book("beta", "b-1", right[0], authors=(right[1],))]),
    )

    assert len(_search().books) == 2


def test_editions_in_different_languages_stay_apart(providers):
    providers(
        _FakeProvider("alpha", [_book("alpha", "a-1", "Emma", language="en")]),
        _FakeProvider("beta", [_book("beta", "b-1", "Emma", language="fr")]),
    )

    assert [book.language for book in _search().books] == ["en", "fr"]


def test_a_providers_own_results_are_never_folded_together(providers):
    providers(_FakeProvider("beta", [_book("beta", "b-1", "Emma"), _book("beta", "b-2", "Emma")]))

    assert _ids(_search()) == ["b-1", "b-2"]


def test_query_matches_rank_first_then_agreement_then_each_providers_order(providers):
    providers(
        _FakeProvider(
            "alpha",
            [
                _book("alpha", "a-loose", "A Study of Regency Novels", authors=("Critic",)),
                _book("alpha", "a-1", "Emma"),
                _book("alpha", "a-shared", "Persuasion"),
            ],
        ),
        _FakeProvider(
            "beta",
            [
                _book("beta", "b-1", "Mansfield Park"),
                _book("beta", "b-2", "Sanditon"),
                _book("beta", "b-shared", "Persuasion"),
            ],
        ),
    )

    assert _ids(_search("austen")) == ["a-shared", "b-1", "a-1", "b-2", "a-loose"]


def test_a_later_page_drops_books_an_earlier_page_showed(providers):
    providers(
        _FakeProvider(
            "alpha", [_book("alpha", "a-1", "Emma")], [_book("alpha", "a-2", "Sanditon")]
        ),
        _FakeProvider(
            "beta", [_book("beta", "b-1", "Mansfield Park")], [_book("beta", "b-2", "Emma")]
        ),
    )

    assert _ids(_search(page=2)) == ["a-2"]


def test_failing_and_unavailable_providers_leave_the_others_answering(providers):
    providers(
        _FakeProvider("alpha", fails=True),
        _FakeProvider("gamma", [_book("gamma", "g-1", "Emma")], available=False),
        _FakeProvider("beta", [_book("beta", "b-1", "Lady Susan")], [_book("beta", "b-2", "Emma")]),
    )

    result = _search()

    assert _ids(result) == ["b-1"]
    assert result.has_more is True


def test_catalogue_notes_in_authors_and_titles_do_not_block_a_merge(providers):
    providers(
        _FakeProvider("alpha", [_book("alpha", "a-1", "Emma")]),
        _FakeProvider(
            "beta",
            [
                _book(
                    "beta", "b-1", "Emma / 3rd printing", authors=("Jane Austen (pseud. of nobody",)
                )
            ],
        ),
    )

    assert len(_search().books) == 1


def test_a_one_letter_typo_still_finds_the_author(providers):
    providers(
        _FakeProvider("alpha", [_book("alpha", "a-off", "Regency Dress", authors=("Jane Smith",))]),
        _FakeProvider("beta", [_book("beta", "b-1", "Emma")]),
    )

    assert _ids(_search("jane austin")) == ["b-1", "a-off"]


def test_a_title_or_author_match_outranks_a_series_only_match(providers):
    providers(
        _FakeProvider(
            "alpha", [_book("alpha", "a-series", "Lady Susan", series_name="Emma and Friends")]
        ),
        _FakeProvider("beta", [_book("beta", "b-title", "Emma")]),
    )

    assert _ids(_search("emma")) == ["b-title", "a-series"]
