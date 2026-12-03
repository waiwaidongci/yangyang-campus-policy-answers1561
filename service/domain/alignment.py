"""Order-preserving exact citation alignment across immutable policy versions.

A revision may move sentences between sections or change offsets.  Old citation
text is never re-interpreted through old offsets in the new body.  Instead the
distinct old citations are ordered by their original location and paired with
currently visible sentences whose characters are exactly equal.

When several maximum-cardinality order-preserving pairings exist, a citation is
accepted only when every optimal pairing sends that citation to the same new
sentence.  This makes duplicate wording ambiguous rather than silently choosing
one occurrence.
"""

from dataclasses import dataclass
from typing import Any, Generic, Sequence, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class SequenceEntry(Generic[T]):
    """One item in an ordered citation/sentence sequence."""

    key: Any
    text: str
    order: tuple[Any, ...] = ()
    payload: T | None = None


@dataclass(frozen=True)
class Pairing(Generic[T]):
    old: SequenceEntry[T]
    new: SequenceEntry[T]


@dataclass(frozen=True)
class AlignmentResult(Generic[T]):
    maximum: int
    canonical: tuple[Pairing[T], ...]
    forced: tuple[Pairing[T], ...]
    consensus: Pairing[T] | None

    @property
    def unambiguous(self) -> bool:
        """True when the canonical maximum pairing is the only optimal pairing."""
        return len(self.forced) == len(self.canonical) and self.maximum == len(self.canonical)


def _outcome_for_old_index(
    old: Sequence[SequenceEntry[T]],
    new: Sequence[SequenceEntry[T]],
    prefix: list[list[int]],
    suffix: list[list[int]],
    optimum: int,
    old_index: int,
) -> tuple[tuple[int, ...], bool]:
    """Return possible new partners and whether this old item may be skipped."""
    partners = tuple(
        new_index
        for new_index, candidate in enumerate(new)
        if old[old_index].text == candidate.text
        and prefix[old_index][new_index] + 1 + suffix[old_index + 1][new_index + 1] == optimum
    )
    skip_best = max(
        prefix[old_index][boundary] + suffix[old_index + 1][boundary]
        for boundary in range(len(new) + 1)
    )
    return partners, skip_best == optimum


def align_exact(
    old: Sequence[SequenceEntry[T]],
    new: Sequence[SequenceEntry[T]],
    *,
    target_old_key: Any = None,
) -> AlignmentResult[T]:
    """Align two ordered sequences by exact character equality.

    The returned canonical pairing is one maximum LCS-style pairing.  ``forced``
    contains pairs that occur in every maximum pairing.  If ``target_old_key``
    identifies an old entry whose outcome is one unique new sentence in every
    maximum pairing, ``consensus`` is that pair.
    """
    n = len(old)
    m = len(new)

    prefix = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            prefix[i][j] = max(prefix[i - 1][j], prefix[i][j - 1])
            if old[i - 1].text == new[j - 1].text:
                prefix[i][j] = max(prefix[i][j], prefix[i - 1][j - 1] + 1)

    suffix = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            suffix[i][j] = max(suffix[i + 1][j], suffix[i][j + 1])
            if old[i].text == new[j].text:
                suffix[i][j] = max(suffix[i][j], suffix[i + 1][j + 1] + 1)

    optimum = prefix[n][m]

    # Reconstruct one deterministic maximum pairing.  On a tie, prefer pairing
    # the current old item with the earliest feasible new item.
    canonical: list[Pairing[T]] = []
    i = n
    j = m
    reversed_pairs: list[Pairing[T]] = []
    while i > 0 and j > 0:
        if old[i - 1].text == new[j - 1].text and prefix[i][j] == prefix[i - 1][j - 1] + 1:
            reversed_pairs.append(Pairing(old[i - 1], new[j - 1]))
            i -= 1
            j -= 1
        elif prefix[i - 1][j] >= prefix[i][j - 1]:
            i -= 1
        else:
            j -= 1
    canonical = tuple(reversed(reversed_pairs))

    forced: list[Pairing[T]] = []
    consensus: Pairing[T] | None = None
    target_index: int | None = None
    if target_old_key is not None:
        target_index = next((index for index, item in enumerate(old) if item.key == target_old_key), None)

    for old_index, old_item in enumerate(old):
        partners, skip_possible = _outcome_for_old_index(
            old, new, prefix, suffix, optimum, old_index
        )
        if len(partners) == 1 and not skip_possible:
            pair = Pairing(old_item, new[partners[0]])
            forced.append(pair)
            if old_index == target_index:
                consensus = pair

    # If no explicit target was supplied, a uniquely forced final old citation is
    # still the natural continuation destination for a follow-up.
    if consensus is None and target_old_key is None and n:
        partners, skip_possible = _outcome_for_old_index(
            old, new, prefix, suffix, optimum, n - 1
        )
        if len(partners) == 1 and not skip_possible:
            consensus = Pairing(old[n - 1], new[partners[0]])

    return AlignmentResult(
        maximum=optimum,
        canonical=canonical,
        forced=tuple(forced),
        consensus=consensus,
    )
