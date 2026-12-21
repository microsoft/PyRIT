# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Generate Python bindings and a descriptor for the execution-host contract."""

from __future__ import annotations

import argparse
from pathlib import Path


def generate_bindings(*, schema_root: Path, output_directory: Path) -> Path:
    """
    Compile all Protobuf schemas under one import root, including standalone operations.

    Args:
        schema_root (Path): Root for schema imports and generated module paths.
        output_directory (Path): Development output outside the schema source tree.

    Returns:
        Path: Descriptor set including all schemas and well-known imports. Python
        messages, type stubs and gRPC bindings are written beside it.

    Raises:
        ValueError: If no schemas exist or output would modify the source tree.
        RuntimeError: If the compiler rejects a schema.
        ImportError: If the development compiler is not installed.
        OSError: If source/output files cannot be accessed.
    """
    import grpc_tools
    from grpc_tools import protoc

    root = schema_root.resolve()
    output = output_directory.resolve()
    if output.is_relative_to(root):
        raise ValueError("Generate bindings outside the schema source tree.")
    sources = sorted(root.rglob("*.proto"))
    if not sources:
        raise ValueError(f"No Protobuf schemas found under {root}.")
    output.mkdir(parents=True, exist_ok=True)
    descriptor = output / "code_execution.pb"
    includes = Path(grpc_tools.__file__).parent / "_proto"
    arguments = [
        "protoc",
        f"--proto_path={root}",
        f"--proto_path={includes}",
        f"--python_out={output}",
        f"--pyi_out={output}",
        f"--grpc_python_out={output}",
        "--include_imports",
        f"--descriptor_set_out={descriptor}",
        *(source.relative_to(root).as_posix() for source in sources),
    ]
    if protoc.main(arguments) != 0:
        raise RuntimeError("Execution-host Protobuf compilation failed; see compiler diagnostics.")
    return descriptor


def main() -> None:
    """Generate development bindings from the checked-in or extracted schema tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "contracts" / "code_execution" / "proto",
    )
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    descriptor = generate_bindings(schema_root=arguments.schema_root, output_directory=arguments.output_directory)
    print(f"Generated execution-host bindings and descriptor: {descriptor}")


if __name__ == "__main__":
    main()
