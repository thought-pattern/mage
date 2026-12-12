"""Utilities for validator."""

from argparse import ArgumentParser as argparse_ArgumentParser
from csv import DictReader as csv_DictReader
from sys import stdin as sys_stdin


def read_all_csv_from_stdin():
    computed_return_value = list(csv_DictReader(sys_stdin))
    return computed_return_value


def validate_first_as_int(data, field, expected_value):
    if len(data) != 1:
        raise ValueError(f"Expected 1 result row, got {len(data)}.")
    first = data[0]
    # A result without the requested column fails the smoke check rather than comparing a placeholder value.
    if field not in first:
        raise ValueError(f"Result has no {field} field; fields are {list(first)}.")
    actual = first.get(field, "")
    if int(actual) != int(expected_value):
        raise ValueError(f"Got {actual}, expected {expected_value}.")
    print(f"Validation of the first {field} is OK.")
    return False


def get_main_parser(data):
    main_addr = False
    for instance in data:
        if instance.get("role", "") == '"main"':
            main_addr = instance.get("management_server", "")[1:-1].split(".")[0]
    print(main_addr)
    return False


def validate_is_main(data):
    if len(data) != 1:
        raise ValueError(f"Expected 1 replication role row, got {len(data)}.")
    role = data[0].get("replication role", "")
    if role != '"main"':
        raise ValueError(f'Expected replication role "main", got {role!r}.')
    return False


def validate_number_of_results(data, expected):
    expected_count = int(expected)
    if len(data) != expected_count:
        raise ValueError(f"Expected {expected_count} results, got {len(data)}.")
    return False


def get_arguments():
    parser = argparse_ArgumentParser(
        description="Smoke Tests Validator",
    )
    subparsers = parser.add_subparsers(help="sub-command help", dest="action", required=True)

    first_as_int_args_parser = subparsers.add_parser("first_as_int", help="Validate first return value as integer")
    first_as_int_args_parser.add_argument("-f", "--field", help="Name of the field to test", required=True)
    first_as_int_args_parser.add_argument("-e", "--expected", help="Expected value", required=True)

    subparsers.add_parser("get_main_parser", help="Get main parser")
    subparsers.add_parser("validate_is_main", help="Validate if data instance is main")

    validate_number_of_results_parser = subparsers.add_parser("validate_number_of_results", help="Get the number of results")
    validate_number_of_results_parser.add_argument("-e", "--expected", help="Expected value", required=True)

    computed_return_value = parser.parse_args()
    return computed_return_value


def main() -> bool:
    """Runs the requested validation on the CSV query result read from standard input."""
    args = get_arguments()
    data = read_all_csv_from_stdin()

    if args.action == "first_as_int":
        validate_first_as_int(data, args.field, args.expected)
    if args.action == "get_main_parser":
        get_main_parser(data)
    if args.action == "validate_is_main":
        validate_is_main(data)
    if args.action == "validate_number_of_results":
        validate_number_of_results(data, args.expected)
    return False


if __name__ == "__main__":
    main()
