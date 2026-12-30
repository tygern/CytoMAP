"""Report how far a long calculation has got, and let the user stop it."""

from typing import Protocol


class Cancelled(Exception):
    """The user stopped the calculation."""


class Progress(Protocol):
    def __call__(self, fraction: float, message: str = "") -> None:
        """Raise ``Cancelled`` if the user has asked to stop."""


def silent(fraction: float, message: str = "") -> None:
    pass
