"""
This script helps to parallelize the binary scanning using cve-bin-tool.

1. Collect binaries to be scanned by `cve-bin-tool` - mostly within
`/usr/lib/memgraph` but also included a few specific files in `/usr/bin`.

2. Reorder the list of files such that a few binaries known to be slowest to
scan are started first (so the quicker ones are done in parallel, assuming we
assign enough threads). The `memgraph` and `mg_import_csv` binaries are by far
the slowest to scan (~20 minutes on Ryzen 9 3900, perhaps a little longer in CI)

3. Run a scan on each file in it's own thread using `ThreadPoolExecutor`, where
each scan will produce a temporary JSON file containing results.

4. Aggregate temporary files into a single JSON file.
"""

from argparse import ArgumentParser as argparse_ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from json import (
    JSONDecodeError as json_JSONDecodeError,
    dump as json_dump,
    load as json_load,
)
from os import (
    getcwd as os_getcwd,
    getenv as os_getenv,
    lstat as os_lstat,
    makedirs as os_makedirs,
    path as os_path,
    replace as os_replace,
    walk as os_walk,
)
from stat import S_ISLNK as stat_S_ISLNK
from subprocess import PIPE as subprocess_PIPE, run as subprocess_run
from tempfile import TemporaryDirectory
from uuid import uuid4 as uuid_uuid4

from tqdm import tqdm

CVE_DIR = os_getenv("CVE_DIR", os_getcwd())


def file_hash(output_dir: str) -> str:
    """
    generate a random temporary filename

    Inputs
    ======
    output_dir: str
       The directory to save the hash file in.

    Returns
    =======
    hash: str
       The temporary file name.
    """

    computed_return_value = f"{output_dir}/{uuid_uuid4().hex}.json"
    return computed_return_value


def find_memgraph_files(start_dir: str) -> list:
    """
    Walk a directory and return a list of all the files in it.

    Inputs
    ======
    start_dir: str
        The directory to start the search from.

    Returns
    =======
    list: A list of all the files in the directory.
    """

    def handle_walk_error(err: OSError) -> None:
        target = err.filename or start_dir
        raise RuntimeError(f"unable to traverse CVE scan directory {target}: {err}") from err

    matches = []
    for dirpath, _, filenames in os_walk(start_dir, onerror=handle_walk_error):
        for filename in filenames:
            fullpath = f"{dirpath}/{filename}"
            try:
                st = os_lstat(fullpath)
            except OSError as err:
                raise RuntimeError(f"unable to inspect CVE scan target {fullpath}: {err}") from err

            is_symlink = stat_S_ISLNK(st.st_mode)

            # Only consider regular files; skip symlinks
            if is_symlink:
                continue

            matches.append(fullpath)
    return matches


def run_cve_scan(target: str, output_dir: str) -> dict:
    """
    Run cve-bin-tool on a single target with JSON output to a file,
    using '-u never' and '-f json'. Returns the JSON string read from the file.
    Captures stdout/stderr so as not to interfere with the progress bar.

    Inputs
    ======
    target: str
        The target that is to be scanned.
    output_dir: str
        The directory where the JSON output will be written.

    Returns
    =======
    str:
        The JSON string read from the file.
    """
    # Ensure the output directory exists
    os_makedirs(output_dir, exist_ok=True)

    # Construct a safe filename from the directory path
    # e.g., "/usr/local/bin" → "usr_local_bin.json"
    output_path = file_hash(output_dir)

    cmd = [
        "cve-bin-tool",
        "-u",
        "never",  # Never update the local CVE database
        "-f",
        "json",  # Output format: JSON
        "-o",
        output_path,  # Write JSON results to this file
        target,  # target to scan
    ]

    # Run the command, capturing stdout/stderr
    # cve-bin-tool exits non-zero when it reports CVEs, so success is judged by the report file below.
    completed = subprocess_run(cmd, stdout=subprocess_PIPE, stderr=subprocess_PIPE, text=True, check=False)

    # Some targets produce no JSON at all; check before opening.
    if not os_path.isfile(output_path):
        raise RuntimeError(f"CVE scan produced no JSON for {target!r} (status {completed.returncode}): {completed.stderr.strip()}")

    try:
        with open(output_path, "r", encoding="utf-8") as f:
            data = json_load(f)
    except (OSError, json_JSONDecodeError) as err:
        raise RuntimeError(f"Could not read JSON for {target!r}: {err}") from err

    return data


def scan_directories_with_progress(dirs_to_scan: list[str], output_dir: str, max_workers: int = 20) -> None:
    """
    Given a list of directories, scan each one in parallel using cve-bin-tool.
    - Uses '-u never' and '-f json'.
    - Writes each JSON result into 'output_dir'.
    - Shows a tqdm progress bar that advances as each scan completes.
    - Publishes the aggregated findings to `cve-bin-tool-memgraph-summary.json` only when every
      requested target completed. Otherwise each failed target's error is printed and RuntimeError
      reports the failed/requested counts, so an incomplete scan never looks like an empty one.

    Inputs
    ======
    dirs_to_scan: List[str]
      A list of directories to scan.
    output_dir: str
      The directory to write the JSON results into.
    max_workers: int
      The maximum number of threads to use. Defaults to 20.
    """
    if not dirs_to_scan:
        raise RuntimeError("no cve-bin-tool scan targets were found")

    results = []
    failures = {}

    if not os_path.isdir(output_dir):
        os_makedirs(output_dir)

    # Submit one task per directory
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_dir = {executor.submit(run_cve_scan, d, output_dir): d for d in dirs_to_scan}

        # Wrap as_completed in tqdm for a live progress bar
        for future in tqdm(
            as_completed(future_to_dir),
            total=len(future_to_dir),
            desc="Scanning directories",
            unit="dir",
        ):
            directory = future_to_dir.get(future, "")
            try:
                json_data = future.result()
            except (RuntimeError, OSError) as err:
                failures[directory] = str(err)
                print(f"Error scanning {directory!r}: {err}")
                continue
            if isinstance(json_data, list):
                results.extend(json_data)
            else:
                results.append(json_data)

    if failures:
        failed = ", ".join(sorted(failures))
        raise RuntimeError(f"cve-bin-tool failed for {len(failures)} of {len(dirs_to_scan)} targets: {failed}")

    summary_path = f"{CVE_DIR}/cve-bin-tool-memgraph-summary.json"
    staged_path = file_hash(output_dir)
    with open(staged_path, "w", encoding="utf-8") as f:
        json_dump(results, f, indent=2)
    os_replace(staged_path, summary_path)


def place_slowest_first(rootfs: str, directories: list[str]) -> list[str]:
    """
    Move the slowest binaries to be scanned to be first in the list, so that
    quicker ones can be scanned in parallel.

    Inputs
    ======
    rootfs: str
        The rootfs directory to scan.
    directories: List[str]
        The directories/files to scan.

    Returns
    =======
    List[str]
        The directories/files to scan, with the slowest ones first.
    """

    # these directories are the slowest to scan, so to speed things up a tiny bit,
    # let's scan them first so they are being done while other threads deal with
    # the quick ones (assumes that we have more threads than slow ones!)
    slow_dirs = [
        "usr/lib/memgraph/memgraph",
        "usr/bin/mg_import_csv",
        "usr/bin/mg_dump",
        "usr/bin/mgconsole",
    ]

    outdirs = []
    for sd in slow_dirs:
        slow_dir = f"{rootfs}/{sd}"
        if os_path.isdir(slow_dir) or os_path.isfile(slow_dir):
            outdirs.append(slow_dir)
        if slow_dir in directories:
            directories.remove(slow_dir)

    outdirs = outdirs + directories
    return outdirs


def main(rootfs: str, max_workers: int) -> None:
    """
    Scan for CVEs in memgraph-specific directories/files.

    Inputs
    ======
    rootfs: str
        The directory where the container root filesystem was extracted to
    max_workers: int
        The maximum number of workers to use
    """
    files = find_memgraph_files(f"{rootfs}/usr/lib/memgraph")
    files = place_slowest_first(rootfs, files)
    # Each run stages its per-target reports in its own directory under CVE_DIR, on the summary's filesystem, so the
    # staged summary can replace the published one atomically.
    with TemporaryDirectory(dir=CVE_DIR, prefix="cve-bin-tool-memgraph-") as staging:
        scan_directories_with_progress(files, staging, max_workers=max_workers)


if __name__ == "__main__":
    parser = argparse_ArgumentParser()
    parser.add_argument("rootfs", type=str, help="docker container root path to scan")
    parser.add_argument("max_workers", type=int, help="maximum number of workers to use")
    args = parser.parse_args()

    main(args.rootfs, args.max_workers)
