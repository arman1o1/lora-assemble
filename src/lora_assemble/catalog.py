"""Catalog of supported Predibase LoRA adapters and base model metadata."""

from __future__ import annotations

from dataclasses import dataclass

BASE_MODEL = "mistralai/Mistral-7B-v0.1"
DEFAULT_ADAPTER_ID = "predibase/magicoder"


@dataclass(frozen=True, slots=True)
class AdapterSpec:
    """Metadata describing a single LoRA adapter."""

    adapter_id: str
    name: str
    description: str
    example: str


ADAPTERS: dict[str, AdapterSpec] = {
    "predibase/cnn": AdapterSpec(
        adapter_id="predibase/cnn",
        name="CNN News Summarization",
        description="Generates summaries in CNN/DailyMail style",
        example="Summarize: The researchers discovered a new species of deep-sea fish...",
    ),
    "predibase/conllpp": AdapterSpec(
        adapter_id="predibase/conllpp",
        name="Named Entity Recognition",
        description="Identifies and extracts named entities from text",
        example="Extract entities: Apple CEO Tim Cook announced the new iPhone in Cupertino.",
    ),
    "predibase/magicoder": AdapterSpec(
        adapter_id="predibase/magicoder",
        name="Code Generation",
        description="Generates code solutions for programming tasks",
        example="Write a Python function to find the factorial of a number.",
    ),
    "predibase/agnews_explained": AdapterSpec(
        adapter_id="predibase/agnews_explained",
        name="News Classification",
        description="Classifies news articles with explanations",
        example="Classify: Tech giants report record profits in Q4 earnings.",
    ),
    "predibase/customer_support": AdapterSpec(
        adapter_id="predibase/customer_support",
        name="Customer Support",
        description="Generates helpful customer support responses",
        example="Customer: My order hasn't arrived yet. It's been 2 weeks.",
    ),
    "predibase/tldr_headline_gen": AdapterSpec(
        adapter_id="predibase/tldr_headline_gen",
        name="Headline Generation",
        description="Creates catchy headlines from article content",
        example="Generate headline: Scientists have discovered water on Mars...",
    ),
    "predibase/tldr_content_gen": AdapterSpec(
        adapter_id="predibase/tldr_content_gen",
        name="TL;DR Summarization",
        description="Creates concise TL;DR summaries",
        example="TL;DR: The meeting covered quarterly results, new product launches...",
    ),
    "predibase/wikisql": AdapterSpec(
        adapter_id="predibase/wikisql",
        name="SQL Query Generation",
        description="Converts natural language to SQL queries",
        example="Convert to SQL: Show all customers from New York with orders over $100",
    ),
    "predibase/hellaswag": AdapterSpec(
        adapter_id="predibase/hellaswag",
        name="Commonsense Reasoning",
        description="Completes scenarios with commonsense understanding",
        example="Complete: A person is cooking pasta. They boil water, add salt, then...",
    ),
    "predibase/jigsaw": AdapterSpec(
        adapter_id="predibase/jigsaw",
        name="Toxicity Detection",
        description="Detects and analyzes toxic content",
        example="Analyze toxicity: This comment contains harsh criticism of the author.",
    ),
    "predibase/drop_explained": AdapterSpec(
        adapter_id="predibase/drop_explained",
        name="Reading Comprehension",
        description="Answers questions about passages with explanations",
        example="Passage: The Eiffel Tower is 330m tall... Question: How tall is it?",
    ),
}


def get_adapter(adapter_id: str) -> AdapterSpec:
    """Return the AdapterSpec for `adapter_id` or raise ValueError if unknown."""
    if adapter_id not in ADAPTERS:
        supported = ", ".join(ADAPTERS)
        raise ValueError(f"Unknown adapter '{adapter_id}'. Supported adapters: {supported}")
    return ADAPTERS[adapter_id]


def list_adapters() -> list[AdapterSpec]:
    """Return all supported adapters in catalog order."""
    return list(ADAPTERS.values())
