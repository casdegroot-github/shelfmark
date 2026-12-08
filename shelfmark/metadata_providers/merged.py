"""Merged search: one search across every enabled metadata provider.

Opt-in through its own settings page. The enabled providers are searched at the same
time, results that name the same book are folded into one, and the list is ranked by how
high each provider placed each book. Every result keeps the provider and id of one real
provider, so details, covers and requests work as they do for that provider.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import TYPE_CHECKING

from shelfmark.core.languages import normalize_language
from shelfmark.core.logger import setup_logger
from shelfmark.core.settings_registry import (
    CheckboxField,
    HeadingField,
    SettingsField,
    register_settings,
)
from shelfmark.core.text_match import author_surname, isbn_variants, significant_tokens
from shelfmark.metadata_providers import (
    BookMetadata,
    MetadataProvider,
    MetadataSearchOptions,
    SearchResult,
    get_enabled_providers,
    get_provider,
    get_provider_kwargs,
    register_provider,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = setup_logger(__name__)

# Reciprocal rank fusion: a book scores 1 / (_RRF_K + rank) for each provider that lists
# it. 60 is the constant from the RRF paper and Elasticsearch's default; it is large
# enough that a book several providers agree on outranks one only a single provider found.
_RRF_K = 60

# Fields a merged result takes from another provider when its own provider left them empty.
_FILLED_FIELDS = (
    "authors",
    "isbn_10",
    "isbn_13",
    "description",
    "publisher",
    "publish_year",
    "language",
    "genres",
    "subtitle",
)


@register_provider("merged")
class MergedProvider(MetadataProvider):
    """Searches every other enabled provider and merges the results."""

    name = "merged"
    display_name = "All enabled providers (merged)"
    requires_auth = False

    def _providers(self) -> list[MetadataProvider]:
        """The enabled, available providers, in the order they are registered."""
        providers = []
        for provider_name in get_enabled_providers():
            if provider_name == self.name:
                continue
            provider = get_provider(provider_name, **get_provider_kwargs(provider_name))
            if provider.is_available():
                providers.append(provider)
        return providers

    def is_available(self) -> bool:
        return bool(self._providers())

    def search(self, options: MetadataSearchOptions) -> list[BookMetadata]:
        return self.search_paginated(options).books

    def search_paginated(self, options: MetadataSearchOptions) -> SearchResult:
        """Search page N of every provider and merge them.

        The merged page is not cut back to ``options.limit``: page N+1 asks each provider
        for its own next page, so a result dropped here would never be shown.
        """
        providers = self._providers()
        if not providers:
            return SearchResult(books=[], page=options.page)

        with ThreadPoolExecutor(
            max_workers=len(providers), thread_name_prefix="MergedSearch"
        ) as executor:
            pages = list(executor.map(lambda p: _search_one(p, options), providers))

        return SearchResult(
            books=_merge_results([page.books for page in pages]),
            page=options.page,
            total_found=max(page.total_found for page in pages),
            has_more=any(page.has_more for page in pages),
        )

    def get_book(self, book_id: str) -> BookMetadata | None:
        # Merged results carry their own provider's name and id, so book lookups go there.
        return None

    def search_by_isbn(self, isbn: str) -> BookMetadata | None:
        for provider in self._providers():
            book = provider.search_by_isbn(isbn)
            if book:
                return book
        return None


def _search_one(provider: MetadataProvider, options: MetadataSearchOptions) -> SearchResult:
    try:
        return provider.search_paginated(options)
    except Exception:  # one failing provider must not fail the merged search
        logger.warning("Merged search: %s failed", provider.name, exc_info=True)
        return SearchResult(books=[], page=options.page)


def _merge_results(results_by_provider: list[list[BookMetadata]]) -> list[BookMetadata]:
    """Fold results that name the same book together and rank them.

    ``results_by_provider`` holds each provider's results in its own order, providers in
    priority order. A merged result is based on its highest-priority provider's book.
    """
    groups: list[list[tuple[int, BookMetadata]]] = []
    scores: list[float] = []

    for priority, rank, book in _round_robin(results_by_provider):
        group_index = next(
            (i for i, group in enumerate(groups) if _belongs_to(book, group)),
            None,
        )
        if group_index is None:
            groups.append([])
            scores.append(0.0)
            group_index = len(groups) - 1
        groups[group_index].append((priority, book))
        scores[group_index] += 1 / (_RRF_K + rank)

    # sorted() is stable, so equal scores keep round-robin order: rank, then priority.
    order = sorted(range(len(groups)), key=lambda i: -scores[i])
    return [_merge_group(groups[i]) for i in order]


def _round_robin(
    results_by_provider: list[list[BookMetadata]],
) -> Iterator[tuple[int, int, BookMetadata]]:
    """Every provider's first result, then every provider's second, and so on."""
    longest = max((len(results) for results in results_by_provider), default=0)
    for rank in range(1, longest + 1):
        for priority, results in enumerate(results_by_provider):
            if rank <= len(results):
                yield priority, rank, results[rank - 1]


def _belongs_to(book: BookMetadata, group: list[tuple[int, BookMetadata]]) -> bool:
    """Whether ``book`` is the same work as a group member and contradicts none of them.

    A provider's own results are never folded together: it already chose to list them
    apart. A known language that differs means another edition the reader may want.
    """
    members = [member for _, member in group]
    language = normalize_language(book.language)
    for member in members:
        if member.provider == book.provider:
            return False
        member_language = normalize_language(member.language)
        if language and member_language and language != member_language:
            return False
    return any(_same_work(book, member) for member in members)


def _same_work(left: BookMetadata, right: BookMetadata) -> bool:
    if _isbns(left) & _isbns(right):
        return True
    title = _title_key(left)
    return bool(title) and title == _title_key(right) and bool(_surnames(left) & _surnames(right))


def _isbns(book: BookMetadata) -> frozenset[str]:
    return isbn_variants(book.isbn_10) | isbn_variants(book.isbn_13)


def _title_key(book: BookMetadata) -> tuple[str, ...]:
    # Providers disagree on whether the subtitle belongs in the title; compare without it.
    return tuple(significant_tokens(book.title.split(":", 1)[0]))


def _surnames(book: BookMetadata) -> set[str]:
    return {surname for author in book.authors if (surname := author_surname(author))}


def _merge_group(group: list[tuple[int, BookMetadata]]) -> BookMetadata:
    members = [book for _, book in sorted(group, key=lambda entry: entry[0])]
    primary, others = members[0], members[1:]
    if not others:
        return primary

    changes: dict[str, object] = {}
    for field_name in _FILLED_FIELDS:
        if not getattr(primary, field_name):
            value = next((v for book in others if (v := getattr(book, field_name))), None)
            if value:
                changes[field_name] = value
    # A cover's aspect hint and a series' position only make sense with their own source.
    if not primary.cover_url:
        donor = next((book for book in others if book.cover_url), None)
        if donor:
            changes.update(cover_url=donor.cover_url, cover_aspect=donor.cover_aspect)
    if not primary.series_name:
        donor = next((book for book in others if book.series_name), None)
        if donor:
            changes.update(
                series_name=donor.series_name,
                series_position=donor.series_position,
                series_count=donor.series_count,
            )

    names = [book.provider_display_name or book.provider for book in members]
    changes["provider_display_name"] = ", ".join(dict.fromkeys(names))
    return replace(primary, **changes)


@register_settings("merged", "Merged Search", icon="search", order=56, group="metadata_providers")
def merged_settings() -> list[SettingsField]:
    """Merged search settings."""
    return [
        HeadingField(
            key="merged_heading",
            title="Merged Search",
            description=(
                "Search every enabled metadata provider at once. Results that name the same "
                "book (shared ISBN, or same title and author) are shown once, with every "
                "provider that found it; a book in another language stays separate."
            ),
        ),
        CheckboxField(
            key="MERGED_ENABLED",
            label="Enable merged search",
            description=(
                'Adds "All enabled providers (merged)" to the metadata provider choices. '
                "Searches take as long as the slowest provider."
            ),
            default=False,
        ),
    ]
