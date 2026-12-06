"""
This script is used for scanning a Docker container's installed APT packages, as
part of an effort to speed up the usage of `cve-bin-tool`.

This script does the following:
1. Executes a command within the container to list all installed packages in a
JSON format. This format only includes the `product` and `version`. We also need
`vendor`, which is less easy to fetch.

2. It then imports the CVE database object directly from cve_bin_tool to map
each of the installed packages to a `vendor` (or multiple in some cases).

3. Saves a CSV with columns: vendor, product, version.

4. Calls cve-bin-tool with the `--input-file` (`-i`) argument pointing to the
CSV file. This will do a direct database lookup for each product, vendor and
version, rather than scanning the iamge itself. The output is a JSON file
containing all CVEs for those installed packages.
"""

from argparse import ArgumentParser as argparse_ArgumentParser
from json import loads as json_loads
from os import getcwd as os_getcwd, getenv as os_getenv
from subprocess import PIPE as subprocess_PIPE, run as subprocess_run

from cve_bin_tool.cvedb import CVEDB

CVE_DIR = os_getenv("CVE_DIR", os_getcwd())


def get_apt_packages(container: str = "memgraph") -> list[dict]:
    """
    Collect the list of installed apt packages within the container.

    Inputs
    ======
    container: str
       Name of the container to scan

    Returns
    =======
    packages: list of installed packages
    """

    cmd = [
        "docker",
        "exec",
        container,
        "dpkg-query",
        "--show",
        '--showformat={"name": "${binary:Package}", "version": "${Version}"}, ',
    ]

    result = subprocess_run(
        cmd,
        stdout=subprocess_PIPE,
        stderr=subprocess_PIPE,
        text=True,  # so that stdout/stderr come back as Python strings
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"docker package query failed with exit code {result.returncode}: {result.stderr}")

    output = result.stdout.strip()
    if not output:
        return []

    # Remove trailing comma and wrap in array brackets
    output = output.rstrip(", ")
    packages = json_loads(f"[{output}]")

    print(f"Found {len(packages)} installed DEB packages")
    return packages


def get_package_vendor_pairs(cve_db: CVEDB, packages: list[dict]) -> list[dict]:
    """
    return the list of vendors for a package

    Inputs
    ======
    cve_db: CVEDB
      CVEDB object to use
    packages: List[str]
      list of installed packages

    Returns
    =======
    pairs: list of vendor/product/version dicts
    """

    computed_return_value = cve_db.get_vendor_product_pairs(packages)
    return computed_return_value


def combine_vendor_product_version(
    packages: list[dict], pairs: list[dict]
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]]]:
    """
    Create the full list of vendor, product and version tuples for matched packages,
    along with the identities of installed packages excluded for lack of a vendor mapping.

    Inputs
    ======
    packages: List[dict]
      list of installed packages
    pairs: List[dict]
      list of vendor/product dicts

    Returns
    =======
    Tuple[List[Tuple[str, str, str]], List[Tuple[str, str]]]
        (matched (vendor, product, version) rows, unmatched (product, version) identities)
    """
    prod_vends: dict[str, list[str]] = {}
    for pair in pairs:
        prod = pair.get("product", "")
        vend = pair.get("vendor", "")
        if not isinstance(prod, str) or not prod or not isinstance(vend, str) or not vend:
            continue
        vends = prod_vends.setdefault(prod, [])
        if vend not in vends:
            vends.append(vend)

    out = []
    unmatched = []
    for package in packages:
        prod = package.get("name", "")
        ver = package.get("version", "")

        vends = prod_vends.get(prod, []) if prod else []
        if vends:
            for vend in vends:
                out.append((vend, prod, ver))
        else:
            unmatched.append((prod, ver))

    return out, unmatched


def save_apt_package_csv(packages):
    """
    Save CSV of package vendors, products and versions

    Inputs:
      packages: List[str]
        list of installed packages
    """

    with open(f"{CVE_DIR}/apt-packages.csv", "w", encoding="utf-8") as f:
        f.write("vendor,product,version\n")
        for package in packages:
            f.write(f"{','.join(package)}\n")
    return False


def run_scan() -> bool:
    """
    Run scan of apt packages and save results to JSON file.
    """

    cmd = [
        "cve-bin-tool",
        "-u",
        "never",  # Never update the local CVE database
        "-f",
        "json",  # Output format: JSON
        "-o",
        f"{CVE_DIR}/cve-bin-tool-apt-summary.json",  # Write JSON results to this file
        "-i",
        f"{CVE_DIR}/apt-packages.csv",
    ]
    result = subprocess_run(
        # The command is an argument list run without a shell; CVE_DIR is the scan directory the CI job exports.
        # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args
        cmd,
        stdout=subprocess_PIPE,
        stderr=subprocess_PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"cve-bin-tool failed with exit code {result.returncode}: {result.stderr}")
    return False


def report_package_coverage(
    packages: list[dict],
    package_info: list[tuple[str, str, str]],
    unmatched_packages: list[tuple[str, str]],
) -> None:
    """Report installed-package lookup coverage and any packages excluded for lack of a vendor mapping."""
    total_packages = len(packages)
    matched_packages = total_packages - len(unmatched_packages)
    if unmatched_packages:
        print(
            f"APT vendor lookup coverage: incomplete ({matched_packages}/{total_packages} installed packages matched; "
            f"{len(unmatched_packages)} unclassified packages excluded; {len(package_info)} vendor/product/version rows)."
        )
        unmatched_labels = ", ".join(
            f"{name}=={version}" if version else (name or "<unnamed>") for name, version in unmatched_packages
        )
        print(f"Unclassified APT packages without vendor mapping: {unmatched_labels}")
    else:
        print(
            f"APT vendor lookup coverage: complete ({matched_packages}/{total_packages} installed packages matched; "
            f"{len(package_info)} vendor/product/version rows)."
        )


def main(container):
    """
    Scan container packages for CVEs

    Inputs
    ======
    container: str
        container name or ID
    """
    cve_db = CVEDB()

    packages = get_apt_packages(container)
    pairs = get_package_vendor_pairs(cve_db, packages)
    package_info, unmatched_packages = combine_vendor_product_version(packages, pairs)
    save_apt_package_csv(package_info)
    report_package_coverage(packages, package_info, unmatched_packages)
    matched_packages = len(packages) - len(unmatched_packages)
    print(
        f"Checking {len(package_info)} vendor/product/version rows covering "
        f"{matched_packages}/{len(packages)} installed packages with cve-bin-tool..."
    )
    run_scan()
    del cve_db
    return False


if __name__ == "__main__":
    parser = argparse_ArgumentParser()
    parser.add_argument("container", type=str)
    args = parser.parse_args()

    main(args.container)
