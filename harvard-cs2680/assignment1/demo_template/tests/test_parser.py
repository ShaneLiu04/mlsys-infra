from minicsv import parse, parse_line


def test_plain():
    assert parse_line("a,b,c") == ["a", "b", "c"]


def test_quoted_separator():
    assert parse_line('"a,b",c') == ["a,b", "c"]


def test_escaped_quote():
    assert parse_line('"say ""hi""",x') == ['say "hi"', "x"]


def test_empty_fields():
    assert parse_line(",,") == ["", "", ""]


def test_parse_skips_blank_lines():
    assert parse("a,b\n\nc,d\n") == [["a", "b"], ["c", "d"]]
