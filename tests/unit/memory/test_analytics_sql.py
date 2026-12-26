# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import inspect

import pytest
from sqlalchemy import UnicodeText, column, select, table
from sqlalchemy.dialects import sqlite
from sqlalchemy.exc import UnsupportedCompilationError
from sqlalchemy.sql.functions import FunctionElement

from pyrit.memory import analytics_sql

_TABLE = table("entries", column("value", UnicodeText), column("other", UnicodeText))
_VALUE, _OTHER = _TABLE.c.value, _TABLE.c.other
_ARGUMENTS = {
    analytics_sql.JsonArrayAggregate: (_VALUE,),
    analytics_sql.JsonArrayEmpty: (_VALUE,),
    analytics_sql.JsonArrayItems: (_VALUE,),
    analytics_sql.JsonArrayLower: (_VALUE,),
    analytics_sql.JsonArrayValue: (_VALUE, "$.items"),
    analytics_sql.JsonClassNamePresent: (_VALUE, "$"),
    analytics_sql.JsonContainer: (_VALUE, "$.items"),
    analytics_sql.JsonIsArray: (_VALUE,),
    analytics_sql.JsonKeyPresent: (_VALUE, "$", "key"),
    analytics_sql.JsonObjectAggregate: (_VALUE, _OTHER),
    analytics_sql.JsonScalar: (_VALUE, "$.key"),
    analytics_sql.UnicodeCaseFold: (_VALUE,),
    analytics_sql.UnicodeLower: (_VALUE,),
    analytics_sql.UnicodeStrip: (_VALUE,),
    analytics_sql.UuidHex: (_VALUE,),
}


def test_every_construct_is_covered() -> None:
    constructs = {
        construct
        for _, construct in inspect.getmembers(analytics_sql, inspect.isclass)
        if construct.__module__ == analytics_sql.__name__ and issubclass(construct, FunctionElement)
    }

    assert constructs == set(_ARGUMENTS)


@pytest.mark.parametrize("construct", _ARGUMENTS, ids=lambda construct: construct.__name__)
def test_statement_using_construct_reports_its_froms(construct: type[FunctionElement[object]]) -> None:
    statement = select(_VALUE).where(construct(*_ARGUMENTS[construct]).is_not(None))

    assert statement.get_final_froms() == [_TABLE]


def test_construct_without_a_dialect_rule_still_fails_to_compile() -> None:
    statement = select(analytics_sql.JsonArrayLower(_VALUE))

    with pytest.raises(UnsupportedCompilationError):
        statement.compile(dialect=sqlite.dialect())
