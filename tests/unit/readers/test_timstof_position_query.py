"""Positions read in one query are the ones a lookup per frame gives."""

import sqlite3
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import pytest

from thyra.readers.bruker.timstof.timstof_reader import BrukerReader

_COLUMNS = "Frame INTEGER, XIndexPos INTEGER, YIndexPos INTEGER, RegionNumber INTEGER"


def _reader(conn: sqlite3.Connection) -> Tuple[Any, List[int]]:
    """What the position methods read, and the frames looked up alone."""
    alone: List[int] = []

    def lookup(frame_id: int, offsets: Optional[Tuple[int, int, int]]) -> Any:
        alone.append(frame_id)
        return BrukerReader._get_frame_coordinates_cached(stub, frame_id, offsets)

    stub: Any = SimpleNamespace(
        _database=lambda: conn,
        _get_frame_coordinates_cached=lookup,
        _position_rows=lambda first, last: BrukerReader._position_rows(
            stub, first, last
        ),
    )
    return stub, alone


def _both(stub: Any, frame_ids: Any, offsets: Any) -> Tuple[List[Any], List[Any]]:
    streamed = list(BrukerReader._iter_frame_coordinates(stub, frame_ids, offsets))
    single = [
        (f, BrukerReader._get_frame_coordinates_cached(stub, f, offsets))
        for f in frame_ids
    ]
    return streamed, single


@pytest.mark.parametrize("offsets", [None, (0, 0, 0), (10, 20, 0)])
@pytest.mark.parametrize("key", ["", ", PRIMARY KEY (Frame)"])
def test_one_query_matches_single_lookups(offsets: Any, key: str) -> None:
    """Gaps, unusable values, a second row and a missing row."""
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE MaldiFrameInfo ({_COLUMNS}{key})")
    rows = [(f, 10 + f % 5, 20 + f // 5, f % 2) for f in range(1, 40) if f % 7]
    rows += [
        (50, None, 20, 0),
        (51, 10.5, 20, 0),
        (52, "text", 20, 0),
        (53, 10, 20, None),
        (54, 12.0, 20, 0),
    ]
    if not key:
        rows += [(54, 99, 99, 0)]  # a second row: the first one counts
    conn.executemany("INSERT INTO MaldiFrameInfo VALUES (?, ?, ?, ?)", rows)
    frame_ids = sorted({r[0] for r in rows} | {60})
    stub, alone = _reader(conn)

    streamed, single = _both(stub, frame_ids, offsets)

    assert streamed == single
    assert [f for f, c in streamed if c is None] == [50, 51, 52, 53]
    assert alone == [60]  # only the frame without a row


@pytest.mark.parametrize("has_table", [True, False])
def test_a_database_the_query_cannot_read_is_read_frame_by_frame(
    has_table: bool,
) -> None:
    """No region column, or no position table at all."""
    conn = sqlite3.connect(":memory:")
    if has_table:
        conn.execute("CREATE TABLE MaldiFrameInfo (Frame, XIndexPos, YIndexPos)")
        conn.executemany(
            "INSERT INTO MaldiFrameInfo VALUES (?, ?, ?)",
            [(f, 3 * f, 7) for f in range(1, 7)],
        )
    stub, alone = _reader(conn)

    streamed, single = _both(stub, range(1, 7), None)

    assert streamed == single
    assert alone == list(range(1, 7))
    x_of_two = 6 if has_table else 1
    assert streamed[1][1] is not None and streamed[1][1][0] == x_of_two


def _plain_run(n_frames: int) -> sqlite3.Connection:
    """Frames ``1..n``, in three regions that take turns."""
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE MaldiFrameInfo ({_COLUMNS}, PRIMARY KEY (Frame))")
    conn.executemany(
        "INSERT INTO MaldiFrameInfo VALUES (?, ?, ?, ?)",
        [(f, f % 9, f // 9, f % 3) for f in range(1, n_frames + 1)],
    )
    return conn


def test_a_selected_region_skips_the_other_regions_rows() -> None:
    """Each frame keeps its own position, never the next row's."""
    stub, alone = _reader(_plain_run(60))

    streamed, single = _both(stub, list(range(2, 61, 3)), (1, 2, 0))

    assert streamed == single
    assert alone == []


def test_frame_numbers_that_are_not_numbers_do_not_stop_the_run() -> None:
    """A table without a key can hold NULL and text as frame numbers."""
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE MaldiFrameInfo (Frame, XIndexPos, YIndexPos, RegionNumber)"
    )
    conn.executemany(
        "INSERT INTO MaldiFrameInfo VALUES (?, ?, 7, 0)",
        [(3, 3), (None, 90), ("text", 91), (1, 1), (2, 2)],
    )
    stub, alone = _reader(conn)

    streamed, single = _both(stub, [1, 2, 3], None)

    assert streamed == single == [(f, (f, 7, 0)) for f in (1, 2, 3)]
    assert alone == []


def test_other_queries_may_run_during_the_pass() -> None:
    """The reader looks up other things on the same connection meanwhile."""
    conn = _plain_run(50)
    stub, _ = _reader(conn)
    seen = []

    for frame_id, coords in BrukerReader._iter_frame_coordinates(
        stub, range(1, 51), None
    ):
        lone = BrukerReader._get_frame_coordinates_cached(stub, frame_id, None)
        assert coords == lone
        seen.append(frame_id)

    assert seen == list(range(1, 51))


def test_a_connection_closed_during_the_pass_gives_no_positions() -> None:
    """As with a lookup per frame: the rest have none, and nothing raises."""
    conn = _plain_run(20)
    stub, _ = _reader(conn)
    frames = BrukerReader._iter_frame_coordinates(stub, range(1, 21), None)
    first = next(frames)
    conn.close()

    rest = list(frames)

    assert first == (1, (1, 0, 0))
    assert [f for f, _ in rest] == list(range(2, 21))
    assert all(coords is None for _, coords in rest)


def test_no_frames_ask_nothing() -> None:
    stub, alone = _reader(_plain_run(3))
    assert list(BrukerReader._iter_frame_coordinates(stub, [], None)) == []
    assert alone == []


def test_the_spot_name_gives_the_region() -> None:
    """A name that states a region wins over the column; others do not."""
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE MaldiFrameInfo ({_COLUMNS}, SpotName TEXT)")
    named = [
        ("R03X001Y002", 3),
        ("R03X002Y002", 3),
        ("R12X001Y002", 12),
        ("R00X001Y002", 0),
        ("R4", 4),
        ("R5Y1", 5),
        ("X1R7", 1),
        ("RX9", 1),
        ("r03X1", 1),
        ("", 1),
        (None, 1),
    ]
    conn.executemany(
        "INSERT INTO MaldiFrameInfo VALUES (?, ?, 8, 1, ?)",
        [(i, i, name) for i, (name, _) in enumerate(named, start=1)],
    )
    stub, _ = _reader(conn)

    positions = BrukerReader._query_maldi_frame_positions(stub)

    assert positions == [
        {"region": region, "raster_x": i, "raster_y": 8}
        for i, (_, region) in enumerate(named, start=1)
    ]
