# thyra/converters/spatialdata/source_state.py

"""Whether the files of a source stayed as they were while it was read (D98).

Two passes over the source notice a file that changes between them, because
the second total of a pixel no longer matches the first. One read has nothing
to compare with, so the size and modification time of every file of the
source are taken before it and compared after it.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

from ...errors import ConversionRefused

logger = logging.getLogger(__name__)

SourceState = Dict[Path, Tuple[int, int]]


def _files(source: Path) -> Iterator[Path]:
    """The files of a folder, or a file and the ones that share its stem."""
    if source.is_dir():
        yield from (p for p in source.rglob("*") if p.is_file())
    elif source.is_file():
        # An imzML file's values are in the .ibd file beside it.
        for path in source.parent.iterdir():
            if path.stem == source.stem and path.is_file():
                yield path


def source_state(source: Any) -> SourceState:
    """Size and modification time of each file; empty for a source without files."""
    state: SourceState = {}
    if source is None:
        return state
    try:
        for path in _files(Path(source)):
            stat = path.stat()
            state[path] = (stat.st_size, stat.st_mtime_ns)
    except OSError as e:
        logger.debug("Could not take the state of %s: %s", source, e)
    return state


def refuse_a_changed_source(before: SourceState) -> None:
    """Refuse when a file is not what it was; a new file is no change.

    Raises:
        ConversionRefused: Naming the first file that changed or is gone.
    """
    for path, was in before.items():
        try:
            stat = path.stat()
        except OSError as e:
            raise ConversionRefused(
                f"{path.name} could not be found again after it was read ({e}); "
                "the store would describe a source that is no longer there"
            ) from e
        if (stat.st_size, stat.st_mtime_ns) != was:
            raise ConversionRefused(
                f"{path.name} changed while it was being read, so the spectra "
                "may come from two versions of it. Convert it again once nothing "
                "writes to it any more"
            )
