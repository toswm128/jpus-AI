"""Errors exposed by the indexing service (mapped to HTTP statuses by the API)."""


class DuplicateDocument(Exception):
    pass


class MissingDocument(Exception):
    pass
