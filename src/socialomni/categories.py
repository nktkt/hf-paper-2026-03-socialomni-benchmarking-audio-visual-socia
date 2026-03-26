"""Domain and subcategory taxonomy for SocialOmni benchmark.

The benchmark covers 2209 videos across 4 domains and 15 subcategories.
"""

from __future__ import annotations

from enum import Enum


class Domain(str, Enum):
    """Top-level domain categories."""

    ENTERTAINMENT = "Entertainment"
    PROFESSIONAL = "Professional"
    DAILY_LIFE = "Daily Life"
    NARRATIVE = "Narrative"


class Subcategory(str, Enum):
    """Fine-grained subcategories (15 total)."""

    # Entertainment domain
    ENTERTAINMENT = "Entertainment"
    SPORTS = "Sports"
    ART = "Art"
    FASHION = "Fashion"

    # Professional domain
    BUSINESS = "Business"
    TECHNOLOGY = "Technology"
    EDUCATION = "Education"
    GENERAL = "General"

    # Daily Life domain
    DAILY = "Daily"
    FOOD = "Food"
    TRAVEL = "Travel"
    HEALTH = "Health"

    # Narrative domain
    EMOTION = "Emotion"
    REAL = "Real"
    OTHERS = "Others"


DOMAIN_TO_SUBCATEGORIES: dict[Domain, frozenset[Subcategory]] = {
    Domain.ENTERTAINMENT: frozenset({
        Subcategory.ENTERTAINMENT,
        Subcategory.SPORTS,
        Subcategory.ART,
        Subcategory.FASHION,
    }),
    Domain.PROFESSIONAL: frozenset({
        Subcategory.BUSINESS,
        Subcategory.TECHNOLOGY,
        Subcategory.EDUCATION,
        Subcategory.GENERAL,
    }),
    Domain.DAILY_LIFE: frozenset({
        Subcategory.DAILY,
        Subcategory.FOOD,
        Subcategory.TRAVEL,
        Subcategory.HEALTH,
    }),
    Domain.NARRATIVE: frozenset({
        Subcategory.EMOTION,
        Subcategory.REAL,
        Subcategory.OTHERS,
    }),
}

SUBCATEGORY_TO_DOMAIN: dict[Subcategory, Domain] = {
    subcat: domain
    for domain, subcats in DOMAIN_TO_SUBCATEGORIES.items()
    for subcat in subcats
}

ALL_DOMAINS: list[Domain] = list(Domain)
ALL_SUBCATEGORIES: list[Subcategory] = list(Subcategory)

NUM_DOMAINS: int = len(ALL_DOMAINS)
NUM_SUBCATEGORIES: int = len(ALL_SUBCATEGORIES)


def get_domain(subcategory: Subcategory) -> Domain:
    """Return the domain for a given subcategory."""
    return SUBCATEGORY_TO_DOMAIN[subcategory]


def get_subcategories(domain: Domain) -> frozenset[Subcategory]:
    """Return all subcategories belonging to a domain."""
    return DOMAIN_TO_SUBCATEGORIES[domain]


def validate_subcategory(subcategory: str) -> Subcategory:
    """Validate and return a Subcategory from a string value.

    Raises:
        ValueError: If the string does not match any subcategory.
    """
    try:
        return Subcategory(subcategory)
    except ValueError:
        valid = [s.value for s in Subcategory]
        msg = f"Unknown subcategory '{subcategory}'. Valid: {valid}"
        raise ValueError(msg) from None


def validate_domain(domain: str) -> Domain:
    """Validate and return a Domain from a string value.

    Raises:
        ValueError: If the string does not match any domain.
    """
    try:
        return Domain(domain)
    except ValueError:
        valid = [d.value for d in Domain]
        msg = f"Unknown domain '{domain}'. Valid: {valid}"
        raise ValueError(msg) from None
