"""Vector store -- a container for vector records.

Think of a ``VectorStore`` like a filing cabinet where every folder
(record) contains a list of numbers (vector) and a label (ID).
The cabinet has one rule: every folder must contain the same number
of pages (dimensions).

The store provides CRUD operations:

- **Create**: Insert a new vector record
- **Read**: Get a record by its ID
- **Update**: Replace a record's vector or metadata
- **Delete**: Remove a record by its ID
- **List**: Get all records in the store

Example:
    >>> from pyvecdb.store import VectorStore
    >>> store = VectorStore(dimensions=3)
    >>> store.insert("song-1", [0.8, 0.2, 0.5], metadata={"genre": "rock"})
    >>> store.get("song-1").metadata["genre"]
    'rock'
    >>> store.count
    1

"""

from pyvecdb.errors import (
    DimensionMismatchError,
    DuplicateIDError,
    InvalidMetadataError,
    RecordNotFoundError,
)
from pyvecdb.record import VectorRecord


def _copy(record: VectorRecord) -> VectorRecord:
    """Return a copy of *record* with its own vector and metadata.

    The store only ever hands out copies, like a library that lends you a
    photocopy: scribble on it all you like, the original stays clean.
    """
    return VectorRecord(
        record_id=record.record_id,
        vector=list(record.vector),
        metadata=dict(record.metadata),
    )


# The only types a metadata value may have. bool is listed for readers:
# Python counts True and False as ints anyway.
METADATA_VALUE_TYPES = (str, int, float, bool)


def _check_metadata(metadata: object) -> None:
    """Raise InvalidMetadataError unless *metadata* maps text keys to allowed values.

    Allowed values are text, whole numbers, decimals and True/False
    (see ``METADATA_VALUE_TYPES``). Checking when data goes in means a
    bad value is caught straight away, with a clear message, instead of
    breaking a filter or a save later on.
    """
    if not isinstance(metadata, dict):
        msg = f"Metadata must be a dict, got {type(metadata).__name__}"
        raise InvalidMetadataError(msg)
    for key, value in metadata.items():  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(key, str):
            msg = f"Metadata key {key!r} must be text (str), got {type(key).__name__}"  # pyright: ignore[reportUnknownArgumentType]
            raise InvalidMetadataError(msg)
        if not isinstance(value, METADATA_VALUE_TYPES):
            msg = (
                f"Metadata value for {key!r} must be str, int, float or bool, "
                f"got {type(value).__name__}"  # pyright: ignore[reportUnknownArgumentType]
            )
            raise InvalidMetadataError(msg)


class VectorStore:
    """A container that stores vector records with the same dimensionality.

    All vectors in a store must have the same number of dimensions.
    Think of it like a spreadsheet where every row has the same number of columns.

    Attributes:
        dimensions: The number of dimensions each vector must have.

    """

    def __init__(self, dimensions: int) -> None:
        """Create a new empty vector store.

        Args:
            dimensions: The number of dimensions for vectors in this store.

        Raises:
            ValueError: If dimensions is less than 1.

        """
        min_dims = 1
        if dimensions < min_dims:
            msg = f"Dimensions must be at least {min_dims}, got {dimensions}"
            raise ValueError(msg)
        self._dimensions = dimensions
        self._records: dict[str, VectorRecord] = {}

    @property
    def dimensions(self) -> int:
        """Return the dimensionality of this store."""
        return self._dimensions

    @property
    def count(self) -> int:
        """Return the number of records in this store."""
        return len(self._records)

    def _check_dimensions(self, vector: list[float]) -> None:
        """Raise DimensionMismatchError if the vector has the wrong length."""
        if len(vector) != self._dimensions:
            msg = f"Expected {self._dimensions} dimensions, got {len(vector)}"
            raise DimensionMismatchError(msg)

    def insert(
        self,
        record_id: str,
        vector: list[float],
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> VectorRecord:
        """Insert a new vector record into the store.

        Args:
            record_id: A unique identifier for this record.
            vector: The vector (list of floats) to store.
            metadata: Optional key-value pairs of extra information. Keys
                are text; values are str, int, float or bool.

        Returns:
            A copy of the newly created VectorRecord.

        Raises:
            DuplicateIDError: If a record with this ID already exists.
            DimensionMismatchError: If the vector has the wrong number of dimensions.
            InvalidMetadataError: If a metadata key isn't text, or a value
                isn't a str, int, float or bool.

        """
        if record_id in self._records:
            msg = f"Record with ID '{record_id}' already exists"
            raise DuplicateIDError(msg)
        self._check_dimensions(vector)
        if metadata is not None:
            _check_metadata(metadata)
        record = VectorRecord(
            record_id=record_id,
            vector=list(vector),
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._records[record_id] = record
        return _copy(record)

    def get(self, record_id: str) -> VectorRecord:
        """Get a record by its ID.

        Args:
            record_id: The ID of the record to retrieve.

        Returns:
            A copy of the matching VectorRecord. Changing the copy doesn't
            change the store; use ``update`` for that.

        Raises:
            RecordNotFoundError: If no record with this ID exists.

        """
        if record_id not in self._records:
            msg = f"No record found with ID '{record_id}'"
            raise RecordNotFoundError(msg)
        return _copy(self._records[record_id])

    def update(
        self,
        record_id: str,
        vector: list[float] | None = None,
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> VectorRecord:
        """Update an existing record's vector and/or metadata.

        Args:
            record_id: The ID of the record to update.
            vector: New vector (optional -- keeps old if not provided).
            metadata: New metadata (optional -- keeps old if not provided).

        Returns:
            A copy of the updated VectorRecord.

        Raises:
            RecordNotFoundError: If no record with this ID exists.
            DimensionMismatchError: If the new vector has wrong dimensions.
            InvalidMetadataError: If the new metadata has a key that isn't
                text or a value that isn't a str, int, float or bool.

        Everything is checked before anything changes, so a refused update
        leaves the record exactly as it was.

        """
        if record_id not in self._records:
            msg = f"No record found with ID '{record_id}'"
            raise RecordNotFoundError(msg)
        record = self._records[record_id]
        if vector is not None:
            self._check_dimensions(vector)
        if metadata is not None:
            _check_metadata(metadata)
        if vector is not None:
            record.vector = list(vector)
        if metadata is not None:
            record.metadata = dict(metadata)
        return _copy(record)

    def delete(self, record_id: str) -> None:
        """Remove a record from the store.

        Args:
            record_id: The ID of the record to delete.

        Raises:
            RecordNotFoundError: If no record with this ID exists.

        """
        if record_id not in self._records:
            msg = f"No record found with ID '{record_id}'"
            raise RecordNotFoundError(msg)
        del self._records[record_id]

    def list_records(self) -> list[VectorRecord]:
        """Return all records in the store as a list.

        Returns:
            Copies of all the VectorRecord objects, in insertion order.

        """
        return [_copy(record) for record in self._records.values()]

    def contains(self, record_id: str) -> bool:
        """Check whether a record with the given ID exists.

        Args:
            record_id: The ID to check for.

        Returns:
            True if the record exists, False otherwise.

        """
        return record_id in self._records

    def clear(self) -> None:
        """Remove all records from the store."""
        self._records.clear()

    def batch_insert(
        self,
        records: list[tuple[str, list[float], dict[str, str | int | float | bool] | None]],
    ) -> list[VectorRecord]:
        """Insert multiple records at once.

        Args:
            records: A list of (record_id, vector, metadata) tuples.

        Returns:
            Copies of the newly created VectorRecord objects.

        This is all-or-nothing: if *any* record is invalid, nothing is inserted
        and the store is left exactly as it was -- like a shopping cart that
        refuses to check out unless every item scans correctly.

        Raises:
            DuplicateIDError: If any ID already exists or is duplicated in the batch.
            DimensionMismatchError: If any vector has wrong dimensions.
            InvalidMetadataError: If any record's metadata isn't allowed.

        """
        # Validate the whole batch first so a bad record never leaves a half-done insert.
        seen_ids: set[str] = set()
        for record_id, vector, metadata in records:
            if record_id in self._records or record_id in seen_ids:
                msg = f"Record with ID '{record_id}' already exists"
                raise DuplicateIDError(msg)
            seen_ids.add(record_id)
            self._check_dimensions(vector)
            if metadata is not None:
                _check_metadata(metadata)

        # Everything checks out -- now it is safe to insert.
        results: list[VectorRecord] = []
        for record_id, vector, metadata in records:
            results.append(self.insert(record_id, vector, metadata))
        return results
