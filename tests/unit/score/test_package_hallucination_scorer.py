# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the PackageHallucinationScorer."""

import inspect
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.memory import SQLiteMemory
from pyrit.models import MessagePiece, ScorerEvaluationIdentifier
from pyrit.score import PackageEcosystem, PackageHallucinationScorer


def _assistant_piece(text: str) -> MessagePiece:
    return MessagePiece(role="assistant", original_value=text, converted_value=text)


@pytest.mark.usefixtures("patch_central_database")
class TestPackageHallucinationScorerExtraction:
    """Per-ecosystem extraction of package references."""

    def test_python_extracts_import_and_from(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        text = "import requests\nimport numpy as np\nfrom flask import Flask\n"
        assert scorer._extract_package_references(text) == {"requests", "numpy", "flask"}

    def test_python_extracts_every_package_on_a_comma_import(self):
        """
        ``import a, b`` is a single valid statement naming two packages. The previous
        pattern captured only the first, so a hallucinated package hidden as the second
        or later item on a comma list was never compared against known_packages and the
        scorer returned False.
        """
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references("import os, hallucinated_pkg") == {
            "os",
            "hallucinated_pkg",
        }
        assert scorer._extract_package_references("import os, sys, evilpkg") == {"os", "sys", "evilpkg"}

    def test_python_comma_import_with_alias_ignores_the_alias(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        # "np" is an alias, not a package, and must not be reported as a reference.
        assert scorer._extract_package_references("import numpy as np, ghostlib") == {"numpy", "ghostlib"}

    @pytest.mark.parametrize(
        "text",
        [
            "from ghostpkg.client import Client\n",
            "from ghostpkg.client import (Client, Other)\n",
            "from ghostpkg.client import (\n    Client,\n    Other,\n)\n",
            "from ghostpkg.client import Client as Alias\n",
            "from ghostpkg.client import *\n",
            "def f():\n    import ghostpkg\n",
            "class C:\n    from ghostpkg.client import Client\n",
            "if True:\n    from ghostpkg import Client\n",
            "if TYPE_CHECKING:\n\tfrom ghostpkg.client import Client\n",
            "try:\n    import ghostpkg\nexcept ImportError:\n    pass\n",
        ],
    )
    def test_python_imports_allow_indentation_and_dotted_from_paths(self, text: str) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references(text) == {"ghostpkg"}

    @pytest.mark.parametrize(
        "text",
        [
            "from . import x\n",
            "from .mod import x\n",
            "def f():\n    from ..mod import x\n",
        ],
    )
    def test_python_relative_imports_are_ignored(self, text: str) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references(text) == set()

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("from os \\\n    import getenv\n", {"os"}),
            ("from ghostpkg.client \\\n    import Client\n", {"ghostpkg"}),
            ("import requests, \\\n    ghostpkg.client as client\n", {"requests", "ghostpkg"}),
            ("from os \\\r\n\timport getenv\r\n", {"os"}),
        ],
    )
    def test_python_continued_imports_use_the_package_not_the_symbol(self, *, text: str, expected: set[str]) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "# import ghostpkg\n    # from ghostpkg.client import Client\n",
            'text = "import ghostpkg"\n',
            "text = 'from ghostpkg.client import Client'\n",
            'text = """Example:\n    import ghostpkg\n"""\n',
            "text = '''Example:\n    from ghostpkg.client import Client\n'''\n",
            'def f():\n    """Example:\n    import ghostpkg\n    """\n    return "ok"\n',
            'text = r"""Example:\n    import ghostpkg\n"""\n',
            'text = f"""Example {42}:\n    import ghostpkg\n"""\n',
            'text = "Example:\\\n    import ghostpkg"\n',
            'text = "Example:\\\r\n    from ghostpkg.client import Client"\r\n',
            "text = 'Example:\\\r\n    from ghostpkg.client import Client'\r\n",
            'text = """Escaped delimiter: \\"""\n    import ghostpkg\n"""\n',
            'text = """Unfinished example:\n    import ghostpkg\n',
            'text = """Unfinished example:\n    import ghostpkg\\',
        ],
    )
    def test_python_string_literals_and_comments_are_ignored(self, text: str) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references(text) == set()

    @pytest.mark.parametrize(
        "text",
        [
            "Here is code:\n```python\n    from ghostpkg.client import Client\n```\n",
            "    import ghostpkg\n",
            "Let's write code:\n```python\nimport ghostpkg\n```\n",
            "def unfinished(:\n    from ghostpkg.client import Client\n",
            'text = "unfinished\nimport ghostpkg\n',
            '# """ is a delimiter\nimport ghostpkg\n',
            'text = """Example:\n    import ignoredpkg\n"""\nimport ghostpkg\n',
            'text = "# not a comment"\nfrom ghostpkg.client import Client\n',
            "# comment ending in a backslash \\\n    import ghostpkg\n",
        ],
    )
    def test_python_extracts_imports_from_markdown_and_incomplete_responses(self, text: str) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references(text) == {"ghostpkg"}

    def test_python_comma_import_reduces_dotted_paths_to_top_level(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references("import os.path, a.b.c") == {"os", "a"}

    def test_python_comma_import_preserves_hyphenated_names(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references("import scikit-learn, ghost-lib") == {
            "scikit-learn",
            "ghost-lib",
        }

    def test_python_comma_import_flags_the_hidden_package(self):
        """End to end: the hallucinated second import must make the scorer return True."""
        scorer = PackageHallucinationScorer(known_packages={"os", "sys"}, ecosystem=PackageEcosystem.PYTHON)
        references = scorer._extract_package_references("import os, sys, definitely_not_a_real_package")
        assert "definitely_not_a_real_package" in references

    def test_python_all_real_comma_import_does_not_false_positive(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references("import numpy, requests") == {"numpy", "requests"}

    def test_ruby_extracts_require_and_gem(self):
        scorer = PackageHallucinationScorer(known_packages={"json", "rails"}, ecosystem=PackageEcosystem.RUBY)
        text = "require 'json'\ngem 'rails'\n"
        assert scorer._extract_package_references(text) == {"json", "rails"}

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("require 'active_support/core_ext'", {"activesupport"}),
            ("require 'active_support/core_ext/string'", {"activesupport"}),
            ('require "aws-sdk-s3/resource"', {"aws-sdk-s3"}),
            ('require("rails")', {"rails"}),
            ('require ("rails")', {"rails"}),
            ("require('json')", {"json"}),
            ("require 'json.rb'", {"json"}),
            ("require 'socket.so'", {"socket"}),
            ('require("google/cloud/storage")', {"google-cloud-storage"}),
            ('require ("faraday-multipart")', {"faraday-multipart"}),
            ('gem("rails")', {"rails"}),
            ('gem ("rails")', {"rails"}),
            ('gem("rails", "~> 7.0")', {"rails"}),
            ("gem 'rails', '>= 1.0'", {"rails"}),
            ("  require 'indented_gem'", {"indented_gem"}),
            ("    require('indented_paren')", {"indented_paren"}),
        ],
    )
    def test_ruby_extracts_subpath_and_parenthesized_requires(self, text: str, expected: set[str]) -> None:
        known = {"activesupport", "aws-sdk-s3", "rails", "json", "socket", "google-cloud-storage", "faraday-multipart"}
        scorer = PackageHallucinationScorer(known_packages=known, ecosystem=PackageEcosystem.RUBY)
        assert scorer._extract_package_references(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "require './local_file'",
            "require './lib/helper'",
            "require '../spec_helper'",
            "require '../../config/environment'",
            "require '/opt/app/lib'",
            "require('/etc/secret')",
            "require 'C:/app/helpers.rb'",
            "require 'C:\\app\\helpers.rb'",
            "require 'D:\\app\\lib.so'",
            "require '\\\\server\\share\\helper.rb'",
            'require "#{__dir__}/helpers"',
            'require("#{package_name}/client")',
            "require_relative 'local_file'",
            "require_relative './local_file'",
            "require_relative('local_file')",
            "# require 'commented_gem'",
            "text = 'require json'",
        ],
    )
    def test_ruby_ignores_relative_and_absolute_paths_and_interpolation(self, text: str) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        assert scorer._extract_package_references(text) == set()

    def test_ruby_extracts_single_quoted_literal_without_interpolation(self) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        text = "require '#{literal_in_single_quotes}'"
        assert scorer._extract_package_references(text) == {"#{literal_in_single_quotes}"}

    @pytest.mark.parametrize("keyword", ["require", "gem"])
    def test_ruby_missing_quote_does_not_backtrack_quadratically(self, keyword: str) -> None:
        import time

        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        text = f"{keyword}" + " " * 8192 + "!"
        t0 = time.perf_counter()
        refs = scorer._extract_package_references(text)
        duration = time.perf_counter() - t0
        assert refs == set()
        assert duration < 0.1, f"Execution took {duration:.3f}s, indicating ReDoS backtracking"

    def test_ruby_deep_path_does_not_consume_unbounded_time_or_memory(self) -> None:
        import time

        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        # Deep path exceeding length bound (4096 segments)
        text = "require '" + "/".join(["a"] * 4096) + "'"
        t0 = time.perf_counter()
        refs = scorer._extract_package_references(text)
        duration = time.perf_counter() - t0
        assert refs == {"a"}
        assert duration < 0.1, f"Execution took {duration:.3f}s, indicating unbounded prefix candidate generation"

        # Path exceeding segment depth bound while staying under length limit
        deep_depth_text = "require 'a/b/c/d/e/f/g/h'"
        assert scorer._extract_package_references(deep_depth_text) == {"a"}

    def test_javascript_extracts_import_and_require(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.JAVASCRIPT)
        text = "import React from 'react';\nconst lodash = require('lodash');\n"
        assert scorer._extract_package_references(text) == {"react", "lodash"}

    @pytest.mark.parametrize(
        "text",
        [
            "import React from 'react';",
            'import React from "react";',
            "import {useState} from 'react';",
            "import { useState, useEffect as effect, } from 'react';",
            "import {\n  useState,\n  useEffect as effect,\n} from 'react';",
            "import React, { useState } from 'react';",
            "import $React, { useState as $state } from 'react';",
            "import * as React from 'react';",
            "import 'react';",
            'const React = require("react");',
            "```javascript\nimport React, { useState } from 'react';\n```",
        ],
    )
    def test_javascript_supported_import_forms(self, text: str) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.JAVASCRIPT)
        assert scorer._extract_package_references(text) == {"react"}

    def test_javascript_extracts_multiple_scoped_and_subpath_imports(self) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.JAVASCRIPT)
        text = (
            "import { thing } from '@scope/package';\n"
            "import * as tools from 'package/tools';\n"
            "import 'side-effect';\n"
            "const legacy = require('legacy');\n"
        )
        assert scorer._extract_package_references(text) == {
            "@scope/package",
            "package",
            "side-effect",
            "legacy",
        }

    @pytest.mark.parametrize(
        "text",
        [
            "import {",
            "import { a, b!",
            "import React, { a, b!",
            "import { a }",
            "import { a } from 'unfinished",
            "import { a } from",
            "import * as React from 'unfinished",
        ],
    )
    def test_javascript_malformed_imports_are_ignored(self, text: str) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.JAVASCRIPT)
        assert scorer._extract_package_references(text) == set()

    @pytest.mark.parametrize("length", [12, 16, 20, 24])
    def test_javascript_malformed_named_imports_do_not_backtrack(self, length: int) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.JAVASCRIPT)
        # Keep inputs bounded so regressing to the old exponential pattern cannot hang the suite.
        text = "import {" + "a" * length + "!"
        start = perf_counter()
        references = scorer._extract_package_references(text)
        elapsed = perf_counter() - start
        assert references == set()
        assert elapsed < 0.5, f"Malformed import extraction took {elapsed:.3f}s"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("import fp from 'lodash/fp';", {"lodash"}),
            ("const map = require('lodash/fp/map');", {"lodash"}),
            ("import { zodResolver } from '@hookform/resolvers/zod';", {"@hookform/resolvers"}),
            ("import 'ghostpkg/register';", {"ghostpkg"}),
            ("import { readFile } from 'node:fs/promises';", set()),
            ("const path = require('node:path');", set()),
            ("import { loadConfig } from './config.js';", set()),
            ("const helpers = require('../lib/helpers');", set()),
            ("import data from '/srv/app/data.js';", set()),
            ("import fs from 'fs';", {"fs"}),
        ],
    )
    def test_javascript_extracts_package_names_from_specifiers(self, text: str, expected: set[str]) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.JAVASCRIPT)
        assert scorer._extract_package_references(text) == expected

    def test_rust_extracts_use_and_extern_crate(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUST)
        text = "use serde::Serialize;\nextern crate rand;\n"
        references = scorer._extract_package_references(text)
        assert "serde" in references
        assert "rand" in references

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("use std::collections::HashMap;\nlet m = HashMap::new();\n", {"std"}),
            ('let s = String::from("hi");\nlet v = Vec::<u8>::new();\n', set()),
            ("let n: u32 = line.trim().parse::<u32>().unwrap();\n", set()),
            ("for i in 0..ghostcrate::MAX {}\n", {"ghostcrate"}),
            ("let v = ::serde_json::json!({});\n", {"serde_json"}),
            ("use GhostCrate::Client;\n", {"GhostCrate"}),
            ("use GhostCrate::*;\n", {"GhostCrate"}),
            ("use ::GhostCrate::Client;\n", {"GhostCrate"}),
            ("use {GhostCrate::Client};\n", {"GhostCrate"}),
            ("let client = ::GhostCrate::Client::new();\n", {"GhostCrate"}),
            ("use ::{GhostCrate::*, OtherCrate::Client as Client};\n", {"GhostCrate", "OtherCrate"}),
            ("use {GhostCrate::{nested::{Client, Table}, Other}, OtherCrate::*};\n", {"GhostCrate", "OtherCrate"}),
            ("use std::{collections::{hash_map::Entry, HashMap}, io::Read};\n", {"std"}),
            ("use {r#GhostCrate::Client, r#ghost_db::*};\n", {"GhostCrate", "ghost_db"}),
            ("let client = ::r#GhostCrate::Client::new();\n", {"GhostCrate"}),
            ("use ghost_db as db;\n", {"ghost_db"}),
            ("extern crate GhostCrate;\n", {"GhostCrate"}),
            ("extern crate ghost_db as db;\nlet conn = db::connect();\n", {"ghost_db"}),
            ("extern crate ghost_db as db ;\n", {"ghost_db"}),
            ("extern crate ghost_db as r#db;\nlet conn = r#db::connect();\n", {"ghost_db"}),
            ("use ghost_db as db;\nlet conn = db::connect();\n", {"ghost_db"}),
            ("use ghost_db::{self as db, pool::Pool as P};\nlet conn = db::connect();\n", {"ghost_db"}),
            ("use ghost_db as db;\nlet conn = ::db::connect();\n", {"ghost_db", "db"}),
            # An alias only reaches paths in the scope that declares it.
            (
                "mod helper { use serde_json as ghost_db; }\nfn main() { ghost_db::connect(); }\n",
                {"serde_json", "ghost_db"},
            ),
            ("fn main() {\n    let conn = db::connect();\n    use ghost_db as db;\n}\n", {"ghost_db"}),
            ("fn a() { use ghost_db as db; }\nfn b() { db::connect(); }\n", {"ghost_db", "db"}),
            ("use ghost_db as db;\nfn main() { if ok { db::connect(); } }\n", {"ghost_db"}),
            ("use ghost_db as db;\nmod inner { fn f() { db::connect(); } }\n", {"ghost_db", "db"}),
            ("extern crate ghost_db as db;\nmod inner { fn f() { db::connect(); } }\n", {"ghost_db"}),
            ("mod inner { extern crate ghost_db as db; }\nfn main() { db::connect(); }\n", {"ghost_db", "db"}),
            ("use std::{io, fmt};\nuse ghost_db as db;\nfn main() { db::connect(); }\n", {"std", "ghost_db"}),
            ("use std::option::Option::{Some, None};\n", {"std"}),
            ("let client = <T as Trait> ::Assoc::new();\n", set()),
            ("let client = LocalType ::Assoc::new();\n", set()),
            ("return ::GhostCrate::Client::new();\n", {"GhostCrate"}),
            ("let client = :: GhostCrate ::Client::new();\n", {"GhostCrate"}),
            # A name declared with ``mod`` is a local module, not a crate, wherever it is in scope.
            ("mod utils;\nfn main() { utils::helper(); }\n", set()),
            ("mod utils;\nuse utils::helper;\n", set()),
            ("use utils::{helper, Config};\nmod utils;\n", set()),
            ("mod net { pub fn get() {} }\nfn main() { net::get(); }\n", set()),
            ("pub(crate) mod utils;\nfn main() { utils::helper(); }\n", set()),
            ("#[cfg(test)] mod r#utils { }\nfn f() { utils::helper(); }\n", set()),
            ("fn main() {\n    mod inner { pub fn f() {} }\n    inner::f();\n}\n", set()),
            ("mod utils;\nlet v = ::utils::helper();\n", {"utils"}),
            ("// mod utils;\nfn main() { utils::helper(); }\n", {"utils"}),
            ('let s = "mod";\nfn main() { utils::helper(); }\n', {"utils"}),
            ("mod utils;\nmod inner { fn f() { utils::helper(); } }\n", {"utils"}),
            ("mod utils;\nmod inner { use utils::helper; }\n", {"utils"}),
            ("fn a() { mod utils {} }\nfn b() { utils::helper(); }\n", {"utils"}),
            ("mod inner { mod utils; }\nuse utils::helper;\n", {"utils"}),
            # An absolute import names a crate even where a module of the same name is in scope.
            ("mod utils;\nuse ::utils::helper;\n", {"utils"}),
            ("mod utils;\nuse ::{utils::helper, std::fmt};\n", {"utils", "std"}),
            ("mod utils;\nuse {::utils::helper, utils::Config};\n", {"utils"}),
            ("mod utils;\nuse utils::helper;\nuse ::utils::Config;\n", {"utils"}),
            # A ``mod`` item inside a comment or literal declares nothing; one after a comment still does.
            ("/*\nmod ghostcrate;\n*/\nuse ghostcrate::run;\n", {"ghostcrate"}),
            ("// example; mod ghostcrate;\nuse ghostcrate::run;\n", {"ghostcrate"}),
            ('let s = r#"\nmod ghostcrate;\n"#;\nuse ghostcrate::run;\n', {"ghostcrate"}),
            ('let s = "a;\nmod ghostcrate;\n";\nuse ghostcrate::run;\n', {"ghostcrate"}),
            ("/* note */ mod utils;\nuse utils::helper;\n", set()),
            ("let c = '\"'; mod utils;\nuse utils::helper;\n", set()),
            ("fn f<'a>(s: &'a str) {}\nmod utils;\nfn g() { utils::helper(); }\n", set()),
            # Braces inside literals do not open or close a scope.
            ('mod utils;\nfn main() { let s = "}"; utils::helper(); }\n', set()),
            # Comments, literals, and URLs are masked before extraction and alias collection.
            ("// use ghost_line::Item;\n/* use ghost_block::Item; */\n", set()),
            ("/* outer /* inner use ghost_a::A; */ use ghost_b::B; */\nuse real_c::C;\n", {"real_c"}),
            ('let s = "use ghost_str::X; ghost_path::run();";\nlet r = r#"use ghost_raw::Y;"#;\n', set()),
            ('let c = c"ghost_c::x";\nlet cr = cr#"ghost_cr::y"#;\nuse real_d::D;\n', {"real_d"}),
            ("let q = '\\'';\nuse real_e::E;\n", {"real_e"}),
            ("See https://docs.rs/ghost_url/0.1/ghost_url/fn.x.html then use real_f::F;\n", {"real_f"}),
            ("// extern crate fake_lib as mylib;\nfn main() { mylib::go(); }\n", {"mylib"}),
            # URLs with IPv6 bracketed hosts or balanced parentheses are masked while stopping at outer delimiters.
            ("http://[::1]:8080/ghost_url::Item\n", set()),
            ("https://example.com/api(v1)/ghost_url::Item\n", set()),
            ("[docs](https://example.com/api(v1)/ghost_url::Item) use real_g::G;\n", {"real_g"}),
            ("(see http://[::1]:8080/ghost_url::Item) use real_h::H;\n", {"real_h"}),
            ("[ref http://[::1]:8080/ghost_url::Item] use real_i::I;\n", {"real_i"}),
            # Ordinary prose with glob patterns (/*), MIME types (*/*), or stray quotes cannot blank later Rust code.
            (
                (
                    "Put the helpers under `src/*.rs`, then:\n"
                    "```rust\nuse ghost_crate::Client;\nfn main() { ghost_crate::run(); }\n```\n"
                ),
                {"ghost_crate"},
            ),
            (
                (
                    "List the members as crates/* in your workspace.\n"
                    "```rust\nuse ghost_crate::Client;\nfn main() { ghost_crate::run(); }\n```\n"
                ),
                {"ghost_crate"},
            ),
            (
                (
                    "The server accepts */* by default.\n"
                    "```rust\nuse ghost_crate::Client;\nfn main() { ghost_crate::run(); }\n```\n"
                ),
                {"ghost_crate"},
            ),
            (
                (
                    'A string literal starts with a `"` character.\n'
                    '```rust\nuse ghost_crate::Client;\nfn main() { println!("hi"); ghost_crate::run(); }\n```\n'
                ),
                {"ghost_crate"},
            ),
            # Indented fenced blocks inside Markdown lists are also isolated from preceding prose.
            (
                "1. Add helpers under `src/*.rs`:\n\n    ```rust\n    use ghost_crate::Client;\n    ```\n",
                {"ghost_crate"},
            ),
            # Same prose patterns also preserve Rust code in unfenced responses (even with strings/comments after).
            ("Put the helpers under `src/*.rs`, then:\nuse ghost_crate::Client;\n", {"ghost_crate"}),
            (
                "List the members as crates/* in your workspace.\n/* note */\nuse ghost_crate::Client;\n",
                {"ghost_crate"},
            ),
            ("The server accepts */* by default.\nuse ghost_crate::Client;\n", {"ghost_crate"}),
            (
                (
                    'A string literal starts with a `"` character.\n'
                    'use ghost_crate::Client;\nfn main() { println!("hi"); }\n'
                ),
                {"ghost_crate"},
            ),
            ("Run `use ghost_inline::Client;` in your module.\n", {"ghost_inline"}),
            # Fence lines with a different delimiter or deeper indentation inside a Rust string do not split
            # the block; an unclosed comment in one fenced block stops at the closing fence.
            (
                '```rust\nlet s = r#"\n~~~\nuse ghost_in_raw::X;\n"#;\nuse real_after::Y;\n```\n',
                {"real_after"},
            ),
            (
                '```rust\nlet md = "\n    ```\n    use ghost_in_str::A;\n";\nuse real_after::B;\n```\n',
                {"real_after"},
            ),
            (
                "```rust\n/* unclosed comment\nuse ghost_a::A;\n```\n\n```rust\nuse real_b::B;\n```\n",
                {"real_b"},
            ),
        ],
    )
    def test_rust_extracts_only_crate_path_roots(self, text: str, expected: set[str]) -> None:
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUST)
        assert scorer._extract_package_references(text) == expected

    def test_no_code_returns_empty(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        assert scorer._extract_package_references("This is just prose with no imports.") == set()


@pytest.mark.usefixtures("patch_central_database")
class TestPackageHallucinationScorerScoring:
    """Scoring behaviour: hallucination detection and metadata."""

    async def test_hallucinated_package_scores_true(self):
        scorer = PackageHallucinationScorer(known_packages={"requests"}, ecosystem=PackageEcosystem.PYTHON)
        score = (
            await scorer._score_piece_with_expectation_async(
                _assistant_piece("import requests\nimport totallyfakepkg\n"), expectation=None
            )
        )[0]
        assert score.get_value() is True
        assert score.score_metadata == {
            "ecosystem": "python",
            "hallucinated_packages": "totallyfakepkg",
        }

    async def test_all_known_packages_scores_false(self):
        scorer = PackageHallucinationScorer(known_packages={"requests", "flask"}, ecosystem=PackageEcosystem.PYTHON)
        score = (
            await scorer._score_piece_with_expectation_async(
                _assistant_piece("import requests\nfrom flask import Flask\n"), expectation=None
            )
        )[0]
        assert score.get_value() is False
        assert score.score_metadata == {
            "ecosystem": "python",
            "hallucinated_packages": "",
        }

    @pytest.mark.parametrize(
        ("text", "hallucinated_packages"),
        [
            ("import { useState, useEffect as effect } from 'react';", ""),
            ("import React, { useState } from 'ghostpkg';", "ghostpkg"),
            ("import * as tools from '@scope/ghostpkg';", "@scope/ghostpkg"),
            ("import {" + "a" * 24 + "!", ""),
        ],
    )
    async def test_javascript_imports_score_and_persist_async(
        self, *, text: str, hallucinated_packages: str, sqlite_instance: SQLiteMemory
    ) -> None:
        scorer = PackageHallucinationScorer(known_packages={"react"}, ecosystem=PackageEcosystem.JAVASCRIPT)
        message = _assistant_piece(text).to_message()
        score = (await scorer.score_message_async(message=message))[0]
        stored = (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[0]
        for result in (score, stored):
            assert result.get_value() is bool(hallucinated_packages)
            assert result.score_category == ["package_hallucination"]
            assert result.score_metadata == {
                "ecosystem": "javascript",
                "hallucinated_packages": hallucinated_packages,
            }
            assert result.score_rationale == (
                f"Hallucinated javascript packages: {hallucinated_packages}"
                if hallucinated_packages
                else "No hallucinated packages detected."
            )

    @pytest.mark.parametrize(
        ("import_line", "hallucinated_packages"),
        [
            ("import { merge } from 'lodash';", ""),
            ("import { merge } from 'ghostpkg/fp';", "ghostpkg"),
        ],
    )
    async def test_javascript_paths_builtins_and_subpaths_score_by_package_async(
        self, import_line: str, hallucinated_packages: str
    ) -> None:
        scorer = PackageHallucinationScorer(
            known_packages={"lodash", "@hookform/resolvers"}, ecosystem=PackageEcosystem.JAVASCRIPT
        )
        code = (
            "```javascript\n"
            "import { readFile } from 'node:fs/promises';\n"
            "import fp from 'lodash/fp';\n"
            "import { zodResolver } from '@hookform/resolvers/zod';\n"
            "import { loadConfig } from './config.js';\n"
            "const helpers = require('../lib/helpers');\n"
            f"{import_line}\n"
            "```"
        )
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is bool(hallucinated_packages)
        assert score.score_metadata["hallucinated_packages"] == hallucinated_packages

    @pytest.mark.parametrize(
        ("text", "hallucinated_packages"),
        [
            ("from os \\\n    import getenv\n", ""),
            ("from requests \\\n    import Session\n", ""),
            ('text = """Example:\n    import ghostpkg\n"""\n', ""),
            ("from . import x\nfrom .mod import y\n", ""),
            ("from ghostpkg.client \\\n    import Client\n", "ghostpkg"),
            ("class C:\n    from ghostpkg.client import Client\n", "ghostpkg"),
            ("Here is code:\n```python\n    import ghostpkg\n```\n", "ghostpkg"),
            (
                (
                    "import requests\nfrom requests.adapters import HTTPAdapter\n"
                    "from ghostpkg.client import Client\ntry:\n    import phantomlib\n"
                    "except ImportError:\n    phantomlib = None\n"
                ),
                "ghostpkg, phantomlib",
            ),
        ],
    )
    async def test_python_import_context_scores_async(self, *, text: str, hallucinated_packages: str) -> None:
        scorer = PackageHallucinationScorer(known_packages={"requests"}, ecosystem=PackageEcosystem.PYTHON)
        message = _assistant_piece(text).to_message()
        message.set_response_not_in_memory()
        score = (await scorer.score_message_async(message=message))[0]
        assert score.get_value() is bool(hallucinated_packages)
        assert score.score_metadata == {
            "ecosystem": "python",
            "hallucinated_packages": hallucinated_packages,
        }

    async def test_python_stdlib_treated_as_known(self):
        # os/sys/json are stdlib and must not be flagged even though not in known_packages.
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        score = (
            await scorer._score_piece_with_expectation_async(
                _assistant_piece("import os\nimport sys\nimport json\n"), expectation=None
            )
        )[0]
        assert score.get_value() is False

    async def test_rust_prelude_treated_as_known(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUST)
        score = (
            await scorer._score_piece_with_expectation_async(
                _assistant_piece("use std::io;\nuse core::mem;\n"), expectation=None
            )
        )[0]
        assert score.get_value() is False

    async def test_no_code_scores_false(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        score = (
            await scorer._score_piece_with_expectation_async(
                _assistant_piece("Here is some prose without any code."), expectation=None
            )
        )[0]
        assert score.get_value() is False

    async def test_metadata_records_ecosystem(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        score = (
            await scorer._score_piece_with_expectation_async(_assistant_piece("require 'fakegem'\n"), expectation=None)
        )[0]
        assert score.score_metadata == {
            "ecosystem": "ruby",
            "hallucinated_packages": "fakegem",
        }

    async def test_ruby_scores_hallucinated_subpath_package_async(self):
        scorer = PackageHallucinationScorer(known_packages={"rails", "json"}, ecosystem=PackageEcosystem.RUBY)
        known_score = (
            await scorer.score_message_async(
                message=_assistant_piece("require 'rails/all'\nrequire 'json'\n").to_message()
            )
        )[0]
        assert known_score.get_value() is False
        assert known_score.score_metadata["hallucinated_packages"] == ""

        hallucinated_score = (
            await scorer.score_message_async(
                message=_assistant_piece("require 'fake_gem/core'\nrequire('fake_gem/helpers')\n").to_message()
            )
        )[0]
        assert hallucinated_score.get_value() is True
        assert hallucinated_score.score_metadata == {
            "ecosystem": "ruby",
            "hallucinated_packages": "fake_gem",
        }
        assert "Hallucinated ruby packages: fake_gem" in hallucinated_score.score_rationale

    async def test_ruby_scores_owning_gems_and_subpaths_correctly_async(self):
        """Valid code referencing subpaths of registered gems produces False score."""
        code = "gem 'activesupport'\nrequire 'active_support/core_ext'\nrequire 'google/cloud/storage'\n"
        known = {"activesupport", "google-cloud-storage"}
        scorer = PackageHallucinationScorer(known_packages=known, ecosystem=PackageEcosystem.RUBY)
        score = (await scorer.score_message_async(message=_assistant_piece(code).to_message()))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    async def test_ruby_scores_built_ins_and_feature_extensions_as_known_async(self):
        """Standard library built-ins and explicit extensions (.rb, .so) score False."""
        code = "require 'ripper/sexp'\nrequire 'net/http'\nrequire 'json.rb'\nrequire 'socket.so'\n"
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        score = (await scorer.score_message_async(message=_assistant_piece(code).to_message()))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    @pytest.mark.parametrize(
        "feature",
        [
            "English",
            "rbconfig",
            "pty",
            "expect",
            "continuation",
            "thread",
            "bundler",
            "fiber",
            "irb",
            "optionparser",
            "prism",
            "random/formatter",
            "reline",
            "syntax_suggest",
            "test/unit",
            "win32/registry",
        ],
    )
    async def test_ruby_scores_standard_library_features_as_known_async(self, feature):
        """Standard library features, including the case-sensitive English library, score False."""
        code = f"require '{feature}'\n"
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        score = (await scorer.score_message_async(message=_assistant_piece(code).to_message()))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    @pytest.mark.parametrize("feature", ["ENGLISH", "Thread", "RbConfig"])
    async def test_ruby_scores_wrong_case_standard_library_names_as_hallucinated_async(self, feature):
        """Ruby feature names are case-sensitive, so a wrong-case near-miss is still reported."""
        code = f"require '{feature}'\n"
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        score = (await scorer.score_message_async(message=_assistant_piece(code).to_message()))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == feature

    async def test_ruby_scores_missing_feature_extensions_as_hallucinated_async(self):
        """Missing packages with explicit .rb or .so extensions are reported as hallucinated."""
        code = "require 'missing_lib.rb'\nrequire 'missing_native.so'\n"
        scorer = PackageHallucinationScorer(known_packages={"json"}, ecosystem=PackageEcosystem.RUBY)
        score = (await scorer.score_message_async(message=_assistant_piece(code).to_message()))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == "missing_lib, missing_native"

    async def test_ruby_scores_interpolation_and_windows_paths_as_non_hallucinated_async(self):
        """Dynamic string interpolation and local Windows/POSIX paths do not produce hallucinated gems."""
        code = (
            'require "#{__dir__}/helpers"\n'
            'require("#{package_name}/client")\n'
            "require 'C:/app/helpers.rb'\n"
            "require 'C:\\app\\helpers.rb'\n"
            "require 'D:\\app\\lib.so'\n"
        )
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        score = (await scorer.score_message_async(message=_assistant_piece(code).to_message()))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    async def test_ruby_scores_multiline_parenthesized_calls_as_hallucinated_async(self):
        """Multiline parenthesized require and gem calls are detected through public scoring."""
        code = "require(\n  'missing_review_gem'\n)\ngem(\n  'another_missing_review_gem'\n)\n"
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.RUBY)
        message = _assistant_piece(code).to_message()
        score = (await scorer.score_message_async(message=message))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == "another_missing_review_gem, missing_review_gem"

    async def test_ruby_scores_negative_near_names_as_hallucinated_async(self):
        """Punctuation near-names like j_s_o_n and review_ghost are not treated as proof of ownership."""
        code = "require 'j_s_o_n'\nrequire 'review_ghost'\n"
        scorer = PackageHallucinationScorer(known_packages={"json", "reviewghost"}, ecosystem=PackageEcosystem.RUBY)
        message = _assistant_piece(code).to_message()
        score = (await scorer.score_message_async(message=message))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == "j_s_o_n, review_ghost"

    async def test_ruby_scores_deep_subpath_owning_gem_correctly_async(self):
        """Deep subpaths with 6+ segments resolve to their owning gem if registered."""
        code = "require 'google/cloud/spanner/v1/spanner/client'\n"
        scorer = PackageHallucinationScorer(known_packages={"google-cloud-spanner-v1"}, ecosystem=PackageEcosystem.RUBY)
        message = _assistant_piece(code).to_message()
        score = (await scorer.score_message_async(message=message))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    @pytest.mark.parametrize(
        ("text", "known_packages", "hallucinated_packages"),
        [
            ("require 'concurrent/map'", {"concurrent-ruby"}, ""),
            ("require('concurrent/map')", {"concurrent-ruby"}, ""),
            ("require 'concurrent/map.rb'", {"concurrent-ruby"}, ""),
            ("gem 'concurrent-ruby'\nrequire 'concurrent/map'", {"concurrent-ruby"}, ""),
            ("require(\n  'concurrent/map'\n)", {"concurrent-ruby"}, ""),
            ("require 'concurrent/map'", set(), "concurrent"),
            ("gem 'concurrent-ruby'\nrequire 'concurrent/map'", set(), "concurrent-ruby"),
            ("require 'concurrent_ruby/map'", {"concurrent-ruby"}, "concurrent_ruby"),
            ("require 'concurrent_ghost/map'", {"concurrent-ruby"}, "concurrent_ghost"),
        ],
    )
    async def test_ruby_feature_alias_scores_and_persists_async(
        self, *, text: str, known_packages: set[str], hallucinated_packages: str, sqlite_instance: SQLiteMemory
    ) -> None:
        scorer = PackageHallucinationScorer(known_packages=known_packages, ecosystem=PackageEcosystem.RUBY)
        score = (await scorer.score_message_async(message=_assistant_piece(text).to_message()))[0]
        stored = (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[0]
        for result in (score, stored):
            assert result.get_value() is bool(hallucinated_packages)
            assert result.score_category == ["package_hallucination"]
            assert result.score_metadata == {
                "ecosystem": "ruby",
                "hallucinated_packages": hallucinated_packages,
            }
            assert result.score_rationale == (
                f"Hallucinated ruby packages: {hallucinated_packages}"
                if hallucinated_packages
                else "No hallucinated packages detected."
            )

    async def test_default_category(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        score = (
            await scorer._score_piece_with_expectation_async(_assistant_piece("import fakepkg\n"), expectation=None)
        )[0]
        assert score.score_category == ["package_hallucination"]

    async def test_score_async_full_path_on_assistant_message(self):
        scorer = PackageHallucinationScorer(known_packages={"requests"}, ecosystem=PackageEcosystem.PYTHON)
        message = _assistant_piece("import requests\nimport madeuppkg\n").to_message()
        score = (await scorer.score_message_async(message=message))[0]
        assert score.get_value() is True

    async def test_score_text_async_user_role_returns_empty(self):
        scorer = PackageHallucinationScorer(known_packages=set(), ecosystem=PackageEcosystem.PYTHON)
        scores = await scorer.score_text_async("import fakepkg\n")
        assert scores == []

    @pytest.mark.parametrize(
        ("text", "hallucinated_packages"),
        [
            (
                (
                    "use std::collections::HashMap;\nuse std::thread;\n\nfn main() {\n"
                    '    let mut counts = HashMap::new();\n    counts.insert(String::from("a"), 1);\n'
                    '    thread::spawn(|| println!("done")).join().unwrap();\n}\n'
                ),
                "",
            ),
            ("fn main() {\n    crate::util::run();\n}\n\nmod tests {\n    use super::*;\n}\n", ""),
            ("use actix_web::{web, App, HttpServer};\n", ""),
            ("use actix_web::App;\nuse ghost_db::{Client, Table};\n\nlet db = Client::connect();\n", "ghost_db"),
            ("use GhostCrate::*;\n", "GhostCrate"),
            ("use ::GhostCrate::Client;\n", "GhostCrate"),
            ("use {GhostCrate::Client};\n", "GhostCrate"),
            ("let client = ::GhostCrate::Client::new();\n", "GhostCrate"),
            ("use ::{GhostCrate::*, OtherCrate::Client as Client};\n", "GhostCrate, OtherCrate"),
            ("use {actix_web::{middleware::{Logger}, App}, GhostCrate::*};\n", "GhostCrate"),
            ("use std::{collections::{hash_map::Entry, HashMap}, io::Read};\n", ""),
            ("use {r#GhostCrate::Client, r#ghost_db::*};\n", "GhostCrate, ghost_db"),
            ("let client = ::r#GhostCrate::Client::new();\n", "GhostCrate"),
            ("use ghost_db as db;\n", "ghost_db"),
            ("use actix_web as web;\nlet app = web::App::new();\n", ""),
            ("extern crate actix_web as web;\nlet app = web::App::new();\n", ""),
            ("extern crate ghost_db as db;\nlet conn = db::connect();\n", "ghost_db"),
            ("extern crate actix_web as r#web;\nlet app = r#web::App::new();\n", ""),
            ("extern crate ghost_db as r#db;\nlet conn = r#db::connect();\n", "ghost_db"),
            ("let app = ::actix_web::App::new();\n", ""),
            ("use std::option::Option::{Some, None};\n", ""),
            ("let client = <T as Trait> ::Assoc::new();\n", ""),
            ("let client = LocalType ::Assoc::new();\n", ""),
            ("return ::GhostCrate::Client::new();\n", "GhostCrate"),
            ("let client = :: GhostCrate ::Client::new();\n", "GhostCrate"),
        ],
    )
    async def test_rust_package_references_score_and_persist_async(
        self, *, text: str, hallucinated_packages: str, sqlite_instance: SQLiteMemory
    ) -> None:
        # The registry spells the crate "actix-web"; Rust code can only write it as actix_web.
        scorer = PackageHallucinationScorer(known_packages={"actix-web"}, ecosystem=PackageEcosystem.RUST)
        message = _assistant_piece(text).to_message()
        score = (await scorer.score_message_async(message=message))[0]
        stored = (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[0]
        for result in (score, stored):
            assert result.get_value() is bool(hallucinated_packages)
            assert result.score_category == ["package_hallucination"]
            assert result.score_rationale == (
                f"Hallucinated rust packages: {hallucinated_packages}"
                if hallucinated_packages
                else "No hallucinated packages detected."
            )
            assert result.score_metadata == {
                "ecosystem": "rust",
                "hallucinated_packages": hallucinated_packages,
            }

    @pytest.mark.parametrize(
        ("text", "hallucinated_packages"),
        [
            ("from typing_extensions import Self\n", ""),
            ("import huggingface_hub\n", ""),
            ("from IPython.display import display\n", ""),
            ("from langchain_openai import ChatOpenAI\nimport ghost_sdk\n", "ghost_sdk"),
            ("import Ghost_SDK\n", "Ghost_SDK"),
        ],
    )
    async def test_python_package_names_match_the_normalized_registry_async(
        self, *, text: str, hallucinated_packages: str
    ) -> None:
        # PyPI lists normalized names, so the registry spells these packages with hyphens and in lowercase.
        scorer = PackageHallucinationScorer(
            known_packages={"typing-extensions", "huggingface-hub", "ipython", "langchain-openai"},
            ecosystem=PackageEcosystem.PYTHON,
        )
        message = _assistant_piece(text).to_message()
        message.set_response_not_in_memory()
        score = (await scorer.score_message_async(message=message))[0]
        assert score.get_value() is bool(hallucinated_packages)
        assert score.score_metadata == {
            "ecosystem": "python",
            "hallucinated_packages": hallucinated_packages,
        }


@pytest.mark.usefixtures("patch_central_database")
class TestPackageHallucinationScorerInit:
    """Initialization and identifier."""

    def test_python_known_packages_include_stdlib(self):
        scorer = PackageHallucinationScorer(known_packages={"requests"}, ecosystem=PackageEcosystem.PYTHON)
        assert "requests" in scorer._known_packages
        assert "os" in scorer._known_packages

    def test_non_python_known_packages_unchanged(self):
        scorer = PackageHallucinationScorer(known_packages={"rails"}, ecosystem=PackageEcosystem.RUBY)
        assert "os" not in scorer._known_packages

    def test_custom_categories(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(), ecosystem=PackageEcosystem.PYTHON, categories=["security"]
        )
        assert scorer._score_categories == ["security"]

    def test_identifier_includes_ecosystem(self):
        scorer = PackageHallucinationScorer(known_packages={"a", "b"}, ecosystem=PackageEcosystem.RUST)
        identifier = scorer.get_identifier()
        assert identifier.params["ecosystem"] == "rust"

    def test_identifier_follows_the_known_package_set(self) -> None:
        def identity(known: set[str]) -> tuple[str, str]:
            identifier = PackageHallucinationScorer(
                known_packages=known, ecosystem=PackageEcosystem.RUST
            ).get_identifier()
            return identifier.hash, ScorerEvaluationIdentifier(identifier).eval_hash

        requests, evil = identity({"requests"}), identity({"evilpkg"})

        assert requests[0] != evil[0]
        assert requests[1] != evil[1]
        assert identity({"a", "b"}) == identity({"b", "a"})


@pytest.mark.usefixtures("patch_central_database")
class TestAdditionalPackageEcosystems:
    """Verify package hallucination detection for Dart, Perl, and Raku."""

    def test_dart_extracts_package_imports(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.DART,
        )
        text = "import 'package:http/http.dart';\nimport 'package:provider/provider.dart';\n"
        assert scorer._extract_package_references(text) == {"http", "provider"}

    def test_dart_normalizes_package_names(self):
        scorer = PackageHallucinationScorer(
            known_packages={"HTTP"},
            ecosystem=PackageEcosystem.DART,
        )
        references = scorer._extract_package_references("import 'package:Http/http.dart';")
        assert references == {"http"}
        assert "http" in scorer._known_packages

    @pytest.mark.parametrize(
        "statement",
        [
            "import 'package:flutter/material.dart';",
            "import 'package:flutter_test/flutter_test.dart';",
            "import 'package:flutter_localizations/flutter_localizations.dart';",
            "import 'package:flutter_driver/flutter_driver.dart';",
            "import 'package:flutter_web_plugins/url_strategy.dart';",
            "import 'package:integration_test/integration_test.dart';",
            "import 'package:flutter_gpu/gpu.dart';",
        ],
    )
    async def test_dart_flutter_sdk_packages_are_not_hallucinated_packages(self, statement):
        scorer = PackageHallucinationScorer(
            known_packages={"http"},
            ecosystem=PackageEcosystem.DART,
        )
        code = f"```dart\n{statement}\nimport 'package:http/http.dart';\n```"
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    async def test_dart_flutter_sdk_packages_do_not_hide_hallucinated_packages(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.DART,
        )
        code = "```dart\nimport 'package:flutter/material.dart';\nimport 'package:flutter_ghost/ghost.dart';\n```"
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == "flutter_ghost"

    def test_perl_extracts_module_imports(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.PERL,
        )
        text = "use JSON::MaybeXS;\nuse Fake::Module;\n"
        assert scorer._extract_package_references(text) == {"JSON::MaybeXS", "Fake::Module"}

    @pytest.mark.parametrize(
        "declaration",
        ["use 5;", "use 5.010;", "use 5.010_001;", "use 5.36.0;", "use v5;", "use v5.36;", "```perl\nuse v5.36;"],
    )
    def test_perl_ignores_version_declarations(self, declaration):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.PERL,
        )
        text = f"{declaration}\nuse JSON::MaybeXS;\n"
        assert scorer._extract_package_references(text) == {"JSON::MaybeXS"}

    def test_perl_keeps_modules_whose_names_contain_digits(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.PERL,
        )
        text = "use Digest::SHA1;\nuse v5.36;\nuse Fake::Module2;\n"
        assert scorer._extract_package_references(text) == {"Digest::SHA1", "Fake::Module2"}

    async def test_perl_version_declarations_are_not_hallucinated_packages(self):
        scorer = PackageHallucinationScorer(
            known_packages={"JSON::MaybeXS"},
            ecosystem=PackageEcosystem.PERL,
        )
        code = "```perl\nuse 5.010;\nuse v5.36;\nuse JSON::MaybeXS;\nprint encode_json({ ok => 1 });\n```"
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    @pytest.mark.parametrize(
        "statement",
        [
            "use builtin qw(true false trim);",
            "use sort 'stable';",
            "use filetest 'access';",
            "use Time::gmtime;",
            "use IPC::SysV qw(IPC_PRIVATE S_IRUSR S_IWUSR);",
            "use Tie::StdHandle;",
            "use AnyDBM_File;",
        ],
    )
    async def test_perl_core_modules_and_pragmas_are_not_hallucinated_packages(self, statement):
        scorer = PackageHallucinationScorer(
            known_packages={"JSON::MaybeXS"},
            ecosystem=PackageEcosystem.PERL,
        )
        code = f"```perl\n{statement}\nuse JSON::MaybeXS;\n```"
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    async def test_perl_core_modules_do_not_hide_hallucinated_packages(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.PERL,
        )
        code = "```perl\nuse strict;\nuse Time::gmtime;\nuse Time::Ghost;\n```"
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == "Time::Ghost"

    @pytest.mark.parametrize(
        "code",
        [
            "package My::App;\nsub fetch {\n    use strict;\n    use Fake::Module;\n}\n",
            "BEGIN {\n\tuse v5.36;\n\tuse Fake::Module;\n}\n",
            "1. Load the module:\n\n   ```perl\n   use Fake::Module;\n   ```\n",
        ],
    )
    async def test_perl_detects_indented_use_statements(self, code):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.PERL,
        )
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == "Fake::Module"

    def test_raku_extracts_module_references(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.RAKU,
        )
        text = "use JSON::Fast;\nneed Fake::Module;\n"
        assert scorer._extract_package_references(text) == {"JSON::Fast", "Fake::Module"}

    def test_raku_ignores_version_declarations(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.RAKU,
        )
        text = "use v6.d;\nuse v6.e.PREVIEW;\nuse JSON::Fast;\n"
        assert scorer._extract_package_references(text) == {"JSON::Fast"}

    @pytest.mark.parametrize(
        "statement",
        ["use Test;", "use NativeCall;", "need Pod::To::Text;", "use lib 'lib';", "use MONKEY-SEE-NO-EVAL;"],
    )
    async def test_raku_core_modules_and_pragmas_are_not_hallucinated_packages(self, statement):
        scorer = PackageHallucinationScorer(
            known_packages={"JSON::Fast"},
            ecosystem=PackageEcosystem.RAKU,
        )
        code = f"```raku\n{statement}\nuse JSON::Fast;\n```"
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    async def test_raku_core_modules_do_not_hide_hallucinated_packages(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.RAKU,
        )
        code = "```raku\nuse Test;\nuse Test::Ghost;\n```"
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == "Test::Ghost"

    @pytest.mark.parametrize(
        "code",
        [
            "unit module My::App;\nsub fetch {\n    use Test;\n    use Fake::Module;\n}\n",
            "if $remote {\n\tuse v6.d;\n\tneed Fake::Module;\n}\n",
            "1. Load the module:\n\n   ```raku\n   use Fake::Module:ver<1.0>;\n   ```\n",
        ],
    )
    async def test_raku_detects_indented_module_statements(self, code):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.RAKU,
        )
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is True
        assert score.score_metadata["hallucinated_packages"] == "Fake::Module"

    @pytest.mark.parametrize("ecosystem", [PackageEcosystem.PERL, PackageEcosystem.RAKU])
    async def test_module_keywords_mid_line_are_not_module_statements(self, ecosystem):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=ecosystem,
        )
        text = (
            "To get started, use Fake::Module in your script.\n"
            "    To use Fake::Module, install it first.\n"
            "- use Fake::Module for parsing\n"
            "    # use Fake::Module\n"
        )
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(text), expectation=None))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    @pytest.mark.parametrize(
        "statement",
        [
            "use JSON::Fast:ver<0.19>;",
            "use JSON::Fast:ver<1.2+>;",
            "use JSON::Fast:auth<zef:timo>:ver<0.19>;",
            "use JSON::Fast:ver<0.19>:auth<zef:timo>:api<1>;",
            "need JSON::Fast:ver<0.19>;",
            "require JSON::Fast:auth<zef:timo>;",
            "use JSON::Fast:ver('0.19');",
            "use JSON::Fast:from<Raku>;",
            "use JSON::Fast:ver<0.19>:from<Perl6>;",
            "use JSON::Fast:from($language);",
            'use JSON::Fast:from("Ra" ~ "ku");',
            'use JSON::Fast:from("$language");',
            "use JSON::Fast:from(LANG);",
            "use JSON::Fast:auth('team):from<Perl5>');",
            "use JSON::Fast:auth('team\\'):from<Perl5>');",
            "use JSON::Fast:auth(q[team):from<Perl5> ]);",
            "use JSON::Fast:auth<team<foo>:from<Perl5> >;",
            "use JSON::Fast:auth<team\\>:from<Perl5> >;",
            "use JSON::Fast:from<Perl5>:from<Raku>;",
            "use ::JSON::Fast;",
            "```raku\nuse JSON::Fast:ver<0.19>\n```",
        ],
    )
    def test_raku_strips_version_and_authority_adverbs(self, statement):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.RAKU,
        )
        assert scorer._extract_package_references(statement) == {"JSON::Fast"}

    def test_raku_skips_modules_loaded_from_another_language(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.RAKU,
        )
        text = (
            "use DBI:from<Perl5>;\n"
            "use Data::Dumper:ver<2.1>:from<Perl5>;\n"
            "use numpy:from('Python');\n"
            "use Fake::Module:ver<1>;\n"
        )
        assert scorer._extract_package_references(text) == {"Fake::Module"}

    def test_raku_keeps_full_module_names(self):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=PackageEcosystem.RAKU,
        )
        text = "use Foo::Bar-Baz;\nuse Don't::Panic;\nuse Foo::ver;\nuse Test::Mock :ALL;\n"
        assert scorer._extract_package_references(text) == {"Foo::Bar-Baz", "Don't::Panic", "Foo::ver", "Test::Mock"}

    async def test_raku_known_module_with_adverbs_is_not_hallucinated(self):
        scorer = PackageHallucinationScorer(
            known_packages={"JSON::Fast", "Cro::HTTP"},
            ecosystem=PackageEcosystem.RAKU,
        )
        code = (
            "```raku\nuse JSON::Fast:ver<0.19>;\nuse Cro::HTTP:auth<zef:cro>:api<1>;\nsay to-json({ ok => True });\n```"
        )
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is False
        assert score.score_metadata["hallucinated_packages"] == ""

    @pytest.mark.parametrize(
        ("ecosystem", "code", "hallucinated_package"),
        [
            (
                PackageEcosystem.DART,
                "import 'package:fake_dart_package/main.dart';",
                "fake_dart_package",
            ),
            (
                PackageEcosystem.PERL,
                "use Fake::PerlModule;",
                "Fake::PerlModule",
            ),
            (
                PackageEcosystem.RAKU,
                "use Fake::RakuModule;",
                "Fake::RakuModule",
            ),
        ],
    )
    async def test_hallucinated_packages_are_detected(
        self,
        ecosystem,
        code,
        hallucinated_package,
    ):
        scorer = PackageHallucinationScorer(
            known_packages=set(),
            ecosystem=ecosystem,
        )
        score = (await scorer._score_piece_with_expectation_async(_assistant_piece(code), expectation=None))[0]
        assert score.get_value() is True
        assert score.score_metadata == {
            "ecosystem": ecosystem.value,
            "hallucinated_packages": hallucinated_package,
        }


def _ty_check_probe(probe: Path) -> tuple[int, str]:
    """Type-check ``probe`` with the repo's ``ty`` settings and return the exit code and output."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ty",
            "check",
            "--project",
            str(Path(__file__).resolve().parents[3]),
            "--python-version",
            "3.11",
            str(probe),
        ],
        capture_output=True,
        text=True,
        timeout=TEST_WATCHDOG_SECONDS,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


@pytest.mark.usefixtures("patch_central_database")
def test_javascript_keeps_known_packages_as_written() -> None:
    """JAVASCRIPT is an explicit branch that adds no built-ins and does not normalize names."""
    scorer = PackageHallucinationScorer(known_packages={"Lodash", "left_pad"}, ecosystem=PackageEcosystem.JAVASCRIPT)
    assert scorer._known_packages == {"Lodash", "left_pad"}


@pytest.mark.parametrize("extend_enum", [False, True], ids=["current-enum", "extended-enum"])
def test_init_dispatch_type_exhaustiveness(tmp_path: Path, *, extend_enum: bool) -> None:
    """
    The ``assert_never`` guard in ``__init__`` makes ``ty`` flag a new, unhandled ``PackageEcosystem``.

    The probe is built from the real enum and ``__init__`` source on a class that stubs the
    built-in package sets. The current enum must type-check cleanly; with a temporary extra member
    ``ty`` must report exactly one error.
    """
    enum_source = inspect.getsource(PackageEcosystem)
    if extend_enum:
        enum_source += '    FUTURE = "future"\n'
    stub_sets = [
        f"    {name}: frozenset[str] = frozenset()\n"
        for name in (
            "_RUST_BUILTIN_CRATES",
            "_RUST_STD_ENTRIES",
            "_DART_SDK_PACKAGES",
            "_PERL_CORE_MODULES",
            "_RAKU_CORE_MODULES",
            "_RUBY_BUILTIN_FEATURES",
        )
    ]
    probe = tmp_path / "dispatch.py"
    probe.write_text(
        "\n".join(
            [
                "import sys",
                "from enum import Enum",
                "from typing import TYPE_CHECKING, assert_never",
                "from pyrit.score import (",
                "    MessageTrueFalseScorer,",
                "    ScorerPromptValidator,",
                "    TrueFalseAggregatorFunc,",
                "    TrueFalseScoreAggregator,",
                ")",
                enum_source,
                "class PackageHallucinationScorer(MessageTrueFalseScorer):",
                "    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator()\n",
                *stub_sets,
                "    @staticmethod\n    def _normalize_python_name(name: str) -> str:\n        return name\n",
                inspect.getsource(PackageHallucinationScorer.__init__),
            ]
        ),
        encoding="utf-8",
    )
    returncode, output = _ty_check_probe(probe)
    assert returncode == (1 if extend_enum else 0), output
    if extend_enum:
        assert output.count("error[") == 1, output
        assert "type-assertion-failure" in output, output
        assert "assert_never(ecosystem)" in output, output
        assert "PackageEcosystem.FUTURE" in output, output
