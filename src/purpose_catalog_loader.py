"""Load and validate the project's immutable experiment purpose catalog."""

import json
from pathlib import Path

from models import Purpose
from sqlite_store import SQLiteStore


class PurposeCatalogError(ValueError):
    pass


def load_purpose_catalog(path: Path | str) -> tuple[Purpose, ...]:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PurposeCatalogError(f"Purpose definition file not found: {source}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PurposeCatalogError(f"Could not read valid UTF-8 JSON from {source}: {exc}") from exc

    if not isinstance(raw, list):
        raise PurposeCatalogError("Purpose catalog must be a JSON array")
    purposes: list[Purpose] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise PurposeCatalogError(f"Purpose at index {index} must be an object")
        missing = {"purpose_id", "name", "description"} - item.keys()
        if missing:
            raise PurposeCatalogError(f"Purpose at index {index} is missing: {', '.join(sorted(missing))}")
        values = (item["purpose_id"], item["name"], item["description"])
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise PurposeCatalogError(f"Purpose at index {index} has an empty or non-text required field")
        purpose_id, name, description = values
        if purpose_id in seen:
            raise PurposeCatalogError(f"Duplicate Purpose ID: {purpose_id}")
        seen.add(purpose_id)
        purposes.append(Purpose(purpose_id, name, description))

    required_ids = {"P000", "P001", "P002", "P003", "P004", "P005"}
    if seen != required_ids:
        missing = sorted(required_ids - seen)
        unexpected = sorted(seen - required_ids)
        raise PurposeCatalogError(f"Purpose IDs do not match Phase 1 catalog; missing={missing}, unexpected={unexpected}")
    return tuple(purposes)


def register_purpose_catalog(path: Path | str, store: SQLiteStore) -> tuple[Purpose, ...]:
    purposes = load_purpose_catalog(path)
    store.register_purposes(purposes)
    return purposes
