"""Service-layer errors.

Services raise these instead of HTTPException so they stay usable outside HTTP,
for example when an agent calls them as tools. app.main maps them to status codes.
"""


class NotFoundError(Exception):
    pass


class InvalidInputError(Exception):
    pass
