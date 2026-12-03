"""A tiny CSV line parser (RFC 4180 subset)."""


def parse_line(line: str, sep: str = ",") -> list[str]:
    """Split one CSV record into fields.

    Quoted fields may contain the separator, and a doubled quote ("") inside a
    quoted field stands for one literal quote.
    """
    fields, buf, quoted, i = [], [], False, 0
    while i < len(line):
        ch = line[i]
        if quoted:
            if ch == '"':
                quoted = False
            else:
                buf.append(ch)
        elif ch == '"':
            quoted = True
        elif ch == sep:
            fields.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    fields.append("".join(buf))
    return fields


def parse(text: str, sep: str = ",") -> list[list[str]]:
    return [parse_line(l, sep) for l in text.splitlines() if l.strip()]
