"""Stimulus registration."""

from models import Stimulus
from sqlite_store import SQLiteStore, utc_timestamp


class StimulusManager:
    def __init__(self, store: SQLiteStore):
        self.store = store

    def register(self, content: str) -> Stimulus:
        return self.store.register_stimulus(content, utc_timestamp())
