from enum import Enum


class DocumentTypeEnum(Enum):
    """Whether a text is encoded as a query or as a document (they can get different prompts)."""

    QUERY = "query"
    DOCUMENT = "document"
