"""Utilities for aggregate build tests."""

from argparse import ArgumentParser as argparse_ArgumentParser
from json import dumps as json_dumps
from os import getenv as os_getenv
from subprocess import run as subprocess_run
from urllib.parse import quote

# Each accepted image type addresses the daily-build index table of the same name.
IMAGE_TYPES = ("memgraph", "mage")


def list_build_files(date: int, image_type: str = "mage") -> list[str]:
    """
    Lists the files in s3 for the current build date

    Input
    =====
    date: int
        Date in the format yyyymmdd
    image_type: str
        `memgraph` or `mage`

    Returns
    =======
    files: list[str]
        list of package s3 keys for this date
    """
    p = subprocess_run(
        [
            "aws",
            "s3",
            "ls",
            f"s3://deps.memgraph.io/daily-build/{image_type}/{date}/",
            "--recursive",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode != 0:
        raise RuntimeError(f"unable to list {image_type} build files for {date}: {p.stderr.strip()}")

    # extract the file keys found
    files = []
    for line in p.stdout.splitlines():
        fields = line.split(None, 3)
        if len(fields) < 4:
            raise RuntimeError(f"unexpected aws s3 ls output line: {line!r}")
        files.append(fields[3])

    return files


def parse_file_os_arch(file, image_type):
    """
    Extracts the OS and CPU architecture from a file name
    Inputs
    ======
    file: str
        s3 key of the package file name
    image_type: str
        `memgraph` or `mage`

    Returns
    =======
    os, arch: strings
        OS and CPU architecture, respectively, respectively
    """

    if image_type == "mage":
        is_deb = file.endswith(".deb")

        if "arm64" in file:
            arch = "arm64"
            os = "Docker (arm64)" if not is_deb else "ubuntu-24.04"
        else:
            arch = "x86_64"
            os = "Docker (x86_64)" if not is_deb else "ubuntu-24.04"

        if "relwithdebinfo" in file:
            arch = f"{arch}-relwithdebinfo"

        if "malloc" in file:
            arch = f"{arch}-malloc"

        if "cuda" in file:
            arch = f"{arch}-cuda"

    elif image_type == "memgraph":
        if "aarch64" in file:
            arch = "arm64"
        else:
            arch = "x86_64"

        if "relwithdebinfo" in file:
            arch = f"{arch}-relwithdebinfo"

        if "malloc" in file:
            arch = f"{arch}-malloc"

        os = file.split("/")[3].replace("-malloc", "").replace("-aarch64", "").replace("-relwithdebinfo", "")
    else:
        raise ValueError(f"Unsupported image_type: {image_type}")

    return os, arch


def group_packages_by_os_arch(files: list[str], return_url: bool = True, image_type: str = "mage") -> dict:
    """
    Classifies each package key by OS and CPU architecture and groups the
    package locations into the nested mapping used by the daily-builds workflow

    Inputs
    ======
    files: List[str]
        list of s3 keys
    return_url: bool
        If True, the URL is returned, otherwise the s3 key
    image_type: str
        `memgraph` or `mage`

    Returns
    =======
    out: dict
        dictionary of the format:
        {
            "ubuntu-24.04: {
                "x86_64": "https://.....",
                "arm64": "https://....."
            }
        }
    """
    out = {}
    for file in files:
        if return_url:
            url = quote(f"https://s3.eu-west-1.amazonaws.com/deps.memgraph.io/{file}", safe=":/")
        else:
            url = file

        os, arch = parse_file_os_arch(file, image_type)

        os_packages = out.get(os, {})
        os_packages[arch] = url
        out[os] = os_packages

    return out


def list_daily_release_packages(date: int, return_url: bool = True, image_type: str = "mage") -> dict:
    """
    returns dict containing all packages for a specific date

    Inputs
    ======
    date: int
        Date in the format yyyymmdd
    return_url: bool
        If True, the URL is returned, otherwise the s3 key
    image_type: str
        `memgraph` or `mage`

    Returns
    =======
    out: dict
        dictionary of the format:
        {
            "ubuntu-24.04: {
                "x86_64": "https://.....",
                "arm64": "https://....."
            }
        }
    """

    files = list_build_files(date, image_type)

    packages = group_packages_by_os_arch(files, return_url, image_type)

    return packages


def main(image_type: str) -> bool:
    """
    Collect BUILD_TEST_RESULTS, CURRENT_BUILD_DATE, s3 keys of packages and
    build a JSON payload to be sent to the daily build repo workflow

    The structure of the payload will be:
    {
        "event_type": "daily-build-update",
        "client_payload": {
            "date": 20250405,
            "tests": "pass",
            "packages": {
                "ubuntu-24.04": {
                    "arm64": "https://s3.eu-west-1.....",
                    "x86_64": "https://s3.eu-west-1....."
                }
            }
        }
    }
    """

    if image_type not in IMAGE_TYPES:
        raise ValueError(f"Unsupported image_type: {image_type}")

    date_value = os_getenv("CURRENT_BUILD_DATE")
    if not isinstance(date_value, str) or not date_value:
        raise RuntimeError("CURRENT_BUILD_DATE must be set")
    try:
        date = int(date_value)
    except ValueError as err:
        raise RuntimeError("CURRENT_BUILD_DATE must be an integer in YYYYMMDD form") from err

    # TODO: add individual test results and URL to each one
    tests = os_getenv("TEST_RESULT")
    if not isinstance(tests, str) or not tests:
        raise RuntimeError("TEST_RESULT must be set")

    # collect packages part of the payload
    packages = list_daily_release_packages(date, image_type=image_type)

    # build the payload dict, print the JSON dump
    payload = {
        "event_type": "trigger_update_index",
        "client_payload": {
            "table": image_type,
            "limit": 42,
            "build_data": {"date": date, "tests": tests, "packages": packages},
        },
    }
    payload = json_dumps(payload)
    print(payload)
    return False


if __name__ == "__main__":
    parser = argparse_ArgumentParser()
    parser.add_argument("image_type", type=str, choices=IMAGE_TYPES, default="mage")
    args = parser.parse_args()

    main(args.image_type)
