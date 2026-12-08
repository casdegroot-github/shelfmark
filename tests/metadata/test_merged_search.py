import pytest

from shelfmark.metadata_providers import (
    BookMetadata,
    MetadataProvider,
    MetadataSearchOptions,
    SearchResult,
)
from shelfmark.metadata_providers.merged import MergedProvider


class _FakeProvider(MetadataProvider):
    requires_auth = False

    def __init__(self, name, display_name, books=(), *, available=True, fails=False):
        self.name = name
        self.display_name = display_name
        self.books = list(books)
        self.available = available
        self.fails = fails

    def is_available(self):
        return self.available

    def search(self, options):
        if self.fails:
            raise RuntimeError("provider down")
        return self.books

    def search_paginated(self, options):
        return SearchResult(books=self.search(options), page=options.page, has_more=True)

    def get_book(self, book_id):
        return None

    def search_by_isbn(self, isbn):
        return None


_DISPLAY_NAMES = {
    "hardcover": "Hardcover",
    "openlibrary": "Open Library",
    "googlebooks": "Google Books",
    "dnb": "DNB",
}


def _book(provider, provider_id, title, authors=("Suzanne Vermeer",), **extra):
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


def _search():
    return MergedProvider().search_paginated(MetadataSearchOptions(query="vermeer"))


def test_same_book_from_two_providers_is_one_result_with_both_sources(providers):
    providers(
        _FakeProvider(
            "hardcover",
            "Hardcover",
            [_book("hardcover", "hc-1", "Après-ski", series_name="Vermeer thrillers")],
        ),
        _FakeProvider(
            "googlebooks",
            "Google Books",
            [
                _book(
                    "googlebooks",
                    "gb-1",
                    "Apres-ski: thriller",
                    authors=("Vermeer, Suzanne",),
                    language="nl",
                    isbn_13="9789400507722",
                )
            ],
        ),
    )

    [book] = _search().books

    assert (book.provider, book.provider_id) == ("hardcover", "hc-1")
    assert book.provider_display_name == "Hardcover, Google Books"
    assert book.series_name == "Vermeer thrillers"
    assert book.language == "nl"
    assert book.isbn_13 == "9789400507722"


def test_shared_isbn_merges_differently_written_titles(providers):
    providers(
        _FakeProvider(
            "openlibrary",
            "Open Library",
            [_book("openlibrary", "ol-1", "Dune", isbn_10="0441013597")],
        ),
        _FakeProvider(
            "googlebooks",
            "Google Books",
            [_book("googlebooks", "gb-1", "Dune (Deluxe Edition)", isbn_13="9780441013593")],
        ),
    )

    assert len(_search().books) == 1


def test_editions_in_different_languages_stay_apart(providers):
    providers(
        _FakeProvider(
            "hardcover", "Hardcover", [_book("hardcover", "hc-1", "Bon Bini Beach", language="en")]
        ),
        _FakeProvider(
            "googlebooks",
            "Google Books",
            [_book("googlebooks", "gb-1", "Bon Bini Beach", language="nl")],
        ),
    )

    assert [book.language for book in _search().books] == ["en", "nl"]


def test_a_providers_own_results_are_never_folded_together(providers):
    providers(
        _FakeProvider(
            "googlebooks",
            "Google Books",
            [
                _book("googlebooks", "gb-1", "Zomerhitte"),
                _book("googlebooks", "gb-2", "Zomerhitte"),
            ],
        ),
    )

    assert [book.provider_id for book in _search().books] == ["gb-1", "gb-2"]


def test_books_several_providers_found_rank_first_then_results_interleave(providers):
    providers(
        _FakeProvider(
            "hardcover",
            "Hardcover",
            [
                _book("hardcover", "hc-a", "Ijskoud"),
                _book("hardcover", "hc-shared", "Zwarte piste"),
            ],
        ),
        _FakeProvider(
            "googlebooks",
            "Google Books",
            [
                _book("googlebooks", "gb-b", "Rooksporen"),
                _book("googlebooks", "gb-c", "Cruise"),
                _book("googlebooks", "gb-shared", "Zwarte Piste"),
            ],
        ),
    )

    assert [book.provider_id for book in _search().books] == ["hc-shared", "hc-a", "gb-b", "gb-c"]


def test_failing_and_unavailable_providers_leave_the_others_answering(providers):
    providers(
        _FakeProvider("hardcover", "Hardcover", fails=True),
        _FakeProvider("dnb", "DNB", [_book("dnb", "dnb-1", "Elfstedentocht")], available=False),
        _FakeProvider("googlebooks", "Google Books", [_book("googlebooks", "gb-1", "Bergkristal")]),
    )

    result = _search()

    assert [book.provider_id for book in result.books] == ["gb-1"]
    assert result.has_more is True
