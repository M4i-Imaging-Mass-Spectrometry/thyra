# thyra/metadata/schema/cli.py
"""The metadata subcommands: ``validate``, ``export-metaspace``, ``metadata``.

``validate`` and ``export-metaspace`` accept either a converted
SpatialData ``.zarr`` store (only the metadata block is read --
validating a 100 GB store is instant) or a standalone metadata ``.json``
document.  ``metadata`` is the one that starts from the other end: it
takes a *raw* source and writes the document a conversion would have
stored, without converting.  All three take ``--merge`` to overlay
user-supplied fields (organism, condition, matrix, ...) that raw files
cannot provide.

Exit status follows the conversion CLI's convention: 0 success,
1 validation errors / no metadata found, 2 usage errors (click).
"""

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import click

from ...datasets import list_datasets
from ...utils.output_files import make_parent_folder, output_file_problem
from ...utils.store_lifecycle import is_incomplete_store_name
from ...utils.windows_paths import prepare_zarr_read_path
from .metaspace import to_metaspace
from .models import MSI_METADATA_UNS_KEY, MSIMetadata
from .store_io import deep_merge, read_msi_metadata_blocks
from .validate import ValidationIssue, check_store_var_conventions, validate_document

logger = logging.getLogger(__name__)


def _resolve_store_path(path: Path) -> Path:
    r"""The path to read ``path`` through, refusing a missing one first.

    ``click.Path(exists=True)`` cannot be used for these arguments. The
    converter writes a store to a deep Windows path through an
    extended-length (``\\?\``) path, and click's existence check runs
    before anything can prepare the path the same way -- so the CLI
    refused to validate a store the CLI had just written, with
    ``Path '...deep.zarr' does not exist`` while the API validated it
    fine (issue #257). Existence is checked here instead, on the
    prepared path, and the same preparation is what the read then uses.
    """
    prepared = prepare_zarr_read_path(path)
    if not prepared.exists():
        raise click.BadParameter(
            f"Path {str(path)!r} does not exist.", param_hint="PATH"
        )
    return prepared


def _check_output_file(output_path: Path) -> None:
    """Refuse an ``-o`` path no folder creation can make writable.

    Before any work, so a refused path costs nothing: the file used to be
    opened only at the end, and a folder given as ``-o`` ended in a
    traceback after the whole source had been read (issue #525). A
    missing folder is created when the file is written.
    """
    problem = output_file_problem(output_path)
    if problem is not None:
        raise click.BadParameter(problem, param_hint="'-o' / '--output'")


def _load_json(path: Path) -> Dict[str, Any]:
    """Parse a JSON file into a mapping, with a CLI-friendly error.

    The bytes go to ``json.loads``, which tells UTF-8, UTF-16 and UTF-32
    apart and skips a byte-order mark. Windows PowerShell 5.1 writes
    ``thyra metadata src > meta.json`` as UTF-16, and with its Out-File
    default set to utf8 it writes UTF-8 with a mark. Text in any other
    encoding, an ANSI code page for instance, is refused in one line, and
    so is JSON nested more than ``_MAX_JSON_DEPTH`` levels deep.

    So is a number that is not finite. ``json.loads`` reads ``1e999`` and
    the tokens ``Infinity`` and ``NaN``, none of which JSON has, and the
    schema's bounds let positive infinity through (issue #494).
    """
    try:
        document = json.loads(path.read_bytes())
    except UnicodeDecodeError as exc:
        raise click.ClickException(
            f"Could not read {path}: it is not UTF-8, UTF-16 or UTF-32 text "
            f"({exc.reason} at byte {exc.start}). Save it as UTF-8."
        ) from exc
    except RecursionError as exc:
        raise click.ClickException(
            f"Could not read {path}: its JSON is nested too deeply to parse."
        ) from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Could not read {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise click.ClickException(f"{path} does not contain a JSON object")
    if _nested_deeper_than(document, _MAX_JSON_DEPTH):
        raise click.ClickException(
            f"Could not read {path}: its JSON is nested too deeply (more than "
            f"{_MAX_JSON_DEPTH} levels). A metadata document is a few levels deep."
        )
    location = _first_non_finite(document)
    if location is not None:
        raise click.ClickException(
            f"Could not read {path}: {location} is not a finite number. JSON "
            "has no NaN or infinity; give a number or leave the field out."
        )
    return document


# Far deeper than any metadata document (about six levels) or overlay. Where
# the parser stops is no bound to rely on: Python 3.14 measures recursion
# against the C stack, and on Linux it parses 100,000 levels, which the
# merge, the validation and the encoder then recurse through (issue #494).
_MAX_JSON_DEPTH = 100


def _nested_deeper_than(document: Any, limit: int) -> bool:
    """Whether ``document`` nests objects or arrays more than ``limit`` deep.

    Walked with a stack rather than by recursion, and stopped at the first
    node past the limit, so a pathological input costs little.
    """
    stack: List[Tuple[Any, int]] = [(document, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > limit:
            return True
        if isinstance(node, dict):
            stack.extend((value, depth + 1) for value in node.values())
        elif isinstance(node, list):
            stack.extend((value, depth + 1) for value in node)
    return False


def _first_non_finite(document: Dict[str, Any]) -> Optional[str]:
    """The dotted location of the first NaN or infinity in ``document``.

    Walked with a stack rather than by recursion. It builds a location for
    every node, so it runs only on a document within ``_MAX_JSON_DEPTH``
    or one Thyra built itself.
    """
    stack: List[Tuple[str, Any]] = [("", document)]
    while stack:
        location, node = stack.pop()
        if isinstance(node, float) and not math.isfinite(node):
            return location or "the document"
        if isinstance(node, dict):
            children = [(str(key), value) for key, value in node.items()]
        elif isinstance(node, list):
            children = [(str(index), value) for index, value in enumerate(node)]
        else:
            continue
        # Reversed, so the first child is popped first.
        for key, value in reversed(children):
            stack.append((f"{location}.{key}" if location else key, value))
    return None


def _render_json(document: Dict[str, Any]) -> str:
    """``document`` as strict JSON, refusing NaN and infinity in one line.

    ``json.dumps`` writes them as the tokens ``NaN`` and ``Infinity``,
    which JSON does not have and a strict reader refuses (issue #494).
    An input holding one is refused when it is read; this catches a value
    that came from a store or a raw source instead.
    """
    try:
        return json.dumps(document, indent=2, allow_nan=False)
    except RecursionError as exc:
        # A backstop: inputs are refused past _MAX_JSON_DEPTH when read, and
        # Thyra's own documents are a few levels deep.
        raise click.ClickException(
            "Nothing was written: the metadata is nested too deeply to write."
        ) from exc
    except ValueError as exc:
        location = _first_non_finite(document) or "a value"
        raise click.ClickException(
            f"Nothing was written: {location} is not a finite number "
            "(NaN or infinity), which JSON cannot hold."
        ) from exc


def _load_documents(path: Path) -> Dict[str, Dict[str, Any]]:
    """Load metadata documents from a store or a JSON file.

    Returns a mapping of label (table name, or the file name for JSON
    input) to document.
    """
    if path.is_file() and path.suffix.lower() == ".json":
        return {path.name: _load_json(path)}

    try:
        blocks = read_msi_metadata_blocks(path)
    except ValueError as exc:
        # A root group with nothing under it is what a conversion stopped
        # early leaves, not a folder of something else (issue #525).
        if (path / "zarr.json").is_file() and not (path / "tables").exists():
            raise click.ClickException(_no_metadata_message(path)) from exc
        raise click.ClickException(str(exc)) from exc
    if not blocks:
        raise click.ClickException(_no_metadata_message(path))
    return blocks


def _no_metadata_message(path: Path) -> str:
    """Why a store holds no metadata block, as far as the path can tell.

    An old Thyra version was the only cause this named, and a conversion
    stopped part-way through its write leaves the same thing behind
    (issue #525). A store written today sits under a temporary
    ``<name>.incomplete-<id>`` name until it is complete, so a path of
    that shape is named for what it is.
    """
    if is_incomplete_store_name(Path(str(path).rstrip("\\/")).name):
        return (
            f"No {MSI_METADATA_UNS_KEY} block found in {path}. It is the "
            "temporary folder of a conversion that did not finish, and "
            "safe to delete when no conversion is running."
        )
    return (
        f"No {MSI_METADATA_UNS_KEY} block found in {path}. Either a "
        "conversion stopped before it finished writing this store, or it "
        "was written by a Thyra version without the metadata schema; "
        "convert the source again with a current version."
    )


def _apply_merge(
    documents: Dict[str, Dict[str, Any]], merge_path: Optional[Path]
) -> Dict[str, Dict[str, Any]]:
    """Overlay a user-supplied JSON document onto every loaded document."""
    if merge_path is None:
        return documents
    overlay = _load_json(merge_path)
    return {label: deep_merge(doc, overlay) for label, doc in documents.items()}


def _store_var_issues(path: Path) -> Dict[str, List[ValidationIssue]]:
    """Per-table var-contract issues; empty for JSON document input."""
    if path.is_file() and path.suffix.lower() == ".json":
        return {}
    try:
        return check_store_var_conventions(path)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _holds_several_datasets(path: Path) -> bool:
    """Whether ``path`` is a store of more than one dataset (never for JSON)."""
    if path.is_file():
        return False
    try:
        return len(list_datasets(path)) > 1
    except ValueError:
        return False


def _check_table_options(
    path: Path,
    documents: Dict[str, Dict[str, Any]],
    table: Optional[str],
    merge_path: Optional[Path],
) -> None:
    """Refuse a ``--table`` or ``--merge`` that cannot be applied as asked.

    ``--merge`` lays one document over a table's metadata, so on a store of
    several datasets it must say which table.
    """
    if table is not None and path.is_file():
        raise click.BadParameter(
            "applies to a store, not to a metadata JSON document.",
            param_hint="'--table'",
        )
    if table is not None and table not in documents:
        raise click.ClickException(
            f"Table {table!r} not found; available: " + ", ".join(sorted(documents))
        )
    if merge_path is not None and table is None and _holds_several_datasets(path):
        raise click.ClickException(
            "The store holds several datasets, and --merge would overlay one "
            "document on every table; pick one with --table. Available: "
            + ", ".join(sorted(documents))
        )


def _echo_issues(label: str, issues: List[ValidationIssue], err: bool = False) -> None:
    """Print one document's findings in a stable, greppable layout.

    ``err`` sends them to stderr, which is where they belong for a
    command whose stdout may be the document itself.
    """
    for issue in sorted(issues, key=lambda i: (i.severity != "error", i.location)):
        location = issue.location or "(document)"
        click.echo(f"  {issue.severity.upper()} {location}: {issue.message}", err=err)


@click.command("validate")
@click.argument("path", type=click.Path(exists=False, path_type=Path))
@click.option(
    "--merge",
    "merge_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="JSON file overlaid onto the metadata before validation.",
)
@click.option(
    "--table",
    default=None,
    help="Validate only this table (needed with --merge on a store of "
    "several datasets).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Emit a machine-readable report on stdout instead of text.",
)
def validate_command(
    path: Path, merge_path: Optional[Path], table: Optional[str], as_json: bool
) -> None:
    """Validate MSI metadata against the Thyra metadata schema.

    PATH is a converted SpatialData .zarr store or a metadata JSON
    document. For a store, the var column contract is checked too
    ('mz' present, numeric, finite, strictly increasing). Exit status
    is 0 when every document conforms (warnings allowed), 1 otherwise,
    so it can gate CI. A store of several datasets is validated table by
    table; --merge there needs --table, so that one document is not laid
    over every dataset.
    """
    path = _resolve_store_path(path)
    documents = _load_documents(path)
    _check_table_options(path, documents, table, merge_path)
    var_issues = _store_var_issues(path)
    if table is not None:
        documents = {label: doc for label, doc in documents.items() if label == table}
        var_issues = {k: v for k, v in var_issues.items() if k == table}
    documents = _apply_merge(documents, merge_path)

    report: Dict[str, Any] = {}
    failed = False
    for label in sorted(set(documents) | set(var_issues)):
        if label in documents:
            _, issues = validate_document(documents[label])
        else:
            # The table exists in the store but carries no metadata
            # block; every table a converter writes gets one.
            issues = [
                ValidationIssue(
                    "error",
                    MSI_METADATA_UNS_KEY,
                    "table carries no msi_metadata block",
                )
            ]
        issues = list(issues) + var_issues.get(label, [])
        errors = [issue for issue in issues if issue.severity == "error"]
        failed = failed or bool(errors)
        report[label] = {
            "valid": not errors,
            "issues": [
                {
                    "severity": issue.severity,
                    "location": issue.location,
                    "message": issue.message,
                }
                for issue in issues
            ],
        }
        if not as_json:
            status = "FAILED" if errors else "OK"
            suffix = ""
            warning_count = len(issues) - len(errors)
            if warning_count:
                suffix = f" ({warning_count} warning(s))"
            click.echo(f"{label}: {status}{suffix}")
            _echo_issues(label, issues)

    if as_json:
        click.echo(json.dumps(report, indent=2))

    if failed:
        raise SystemExit(1)


def _select_document(
    documents: Dict[str, Dict[str, Any]], table: Optional[str]
) -> Tuple[str, Dict[str, Any]]:
    """Pick the document to export when a store holds several tables."""
    if table is not None:
        if table not in documents:
            raise click.ClickException(
                f"Table {table!r} not found; available: " + ", ".join(sorted(documents))
            )
        return table, documents[table]
    if len(documents) == 1:
        return next(iter(documents.items()))
    raise click.ClickException(
        "The store has metadata for several tables; pick one with --table. "
        "Available: " + ", ".join(sorted(documents))
    )


def _validated_model(label: str, document: Dict[str, Any]) -> MSIMetadata:
    """Validate before export; refuse to export a non-conforming document."""
    meta, issues = validate_document(document)
    if meta is None:
        click.echo(f"{label}: metadata does not conform to the schema:", err=True)
        _echo_issues(label, [i for i in issues if i.severity == "error"])
        raise SystemExit(1)
    return meta


@click.command("export-metaspace")
@click.argument("path", type=click.Path(exists=False, path_type=Path))
@click.option(
    "--merge",
    "merge_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="JSON file overlaid onto the metadata before export.",
)
@click.option(
    "--table",
    default=None,
    help="Table to export when the store has several (default: the only one).",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output file (default: <input>.metaspace.json next to the input; "
    "'-' for stdout).",
)
def export_metaspace_command(
    path: Path,
    merge_path: Optional[Path],
    table: Optional[str],
    output_path: Optional[Path],
) -> None:
    """Write the METASPACE submission metadata JSON for a dataset.

    PATH is a converted SpatialData .zarr store or a metadata JSON
    document. Required fields the metadata does not carry are emitted
    empty and reported as warnings on stderr; fill them via --merge or
    on the METASPACE submission form.
    """
    path = _resolve_store_path(path)
    to_stdout = output_path is not None and str(output_path) == "-"
    if output_path is None:
        output_path = path.with_name(path.stem + ".metaspace.json")
    if not to_stdout:
        _check_output_file(output_path)
    documents = _apply_merge(_load_documents(path), merge_path)
    label, document = _select_document(documents, table)
    meta = _validated_model(label, document)

    metaspace_document, warnings = to_metaspace(meta)
    for warning in warnings:
        click.echo(f"warning: {warning}", err=True)

    rendered = _render_json(metaspace_document)
    if to_stdout:
        click.echo(rendered)
        return

    make_parent_folder(output_path)
    output_path.write_text(rendered + "\n", encoding="utf-8")
    click.echo(f"Wrote METASPACE metadata for {label} to {output_path}")
    if warnings:
        click.echo(
            f"{len(warnings)} required field(s) are still empty; complete "
            "them before submitting.",
            err=True,
        )


@click.command("metadata")
@click.argument("input", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--merge",
    "merge_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="JSON file overlaid onto the metadata before validation.",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output file (default: stdout; '-' is stdout too).",
)
def metadata_command(
    input: Path, merge_path: Optional[Path], output_path: Optional[Path]
) -> None:
    """Write a raw MSI source's metadata document without converting it.

    INPUT is a file or folder in any format Thyra reads. The document is
    the same versioned msi_metadata block a conversion would write into
    the store, built straight from the vendor metadata. Nothing is
    written beside the input, and for every format but Waters no spectra
    are read and no vendor SDK is loaded; a Waters run is described
    through the MassLynx library, which reads every scan.

    Validation issues are reported on stderr and the exit status follows
    them: 0 when the document conforms (warnings allowed), 1 otherwise.
    The document is written either way -- a metadata document that does
    not conform is still the metadata of that acquisition, and for a
    source with no raster it is the only kind there is, since the schema
    requires a pixel size (see docs/design-decisions.md). A document
    holding a number JSON cannot hold (NaN or infinity) is not written.
    """
    # Imported here rather than at module scope: reading a source pulls
    # in the reader registry and with it every reader, which `thyra
    # validate` and `thyra export-metaspace` have no use for.
    from ..document import read_metadata_document

    to_stdout = output_path is None or str(output_path) == "-"
    if output_path is not None and not to_stdout:
        _check_output_file(output_path)
    try:
        document = read_metadata_document(input)
    except Exception as exc:
        raise click.ClickException(f"Could not read {input}: {exc}") from exc

    if merge_path is not None:
        document = deep_merge(document, _load_json(merge_path))

    _, issues = validate_document(document)
    errors = [issue for issue in issues if issue.severity == "error"]

    try:
        rendered = _render_json(document)
    except click.ClickException:
        # Nothing is written, but what the document says is still reported.
        if issues:
            click.echo(f"{input.name}:", err=True)
            _echo_issues(input.name, issues, err=True)
        raise
    if output_path is None or to_stdout:
        click.echo(rendered)
    else:
        make_parent_folder(output_path)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        click.echo(f"Wrote the metadata of {input.name} to {output_path}", err=True)

    if issues:
        click.echo(f"{input.name}:", err=True)
        _echo_issues(input.name, issues, err=True)
    if errors:
        raise SystemExit(1)


# Consumed by thyra.__main__ to dispatch `thyra <subcommand>` without
# disturbing the positional `thyra INPUT OUTPUT` conversion interface.
METADATA_SUBCOMMANDS: Dict[str, click.Command] = {
    "metadata": metadata_command,
    "validate": validate_command,
    "export-metaspace": export_metaspace_command,
}
