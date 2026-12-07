"""Read CrealityScan's ``project.obp``.

The file is a small YAML document, for example::

    name: project
    data_dir: pQSBv_5VhE_4adr_zhwk
    combinations:
      []
    sessions:
      - slTylDh_DJhLOn_6mmn49_sbcuP2
      - sTy6WA3_5QEpfQ_7vDkcc_jgySTN
    platform: windows

Only ``data_dir`` and ``sessions`` matter here. PyYAML is not in the merge
venv, so this reads the subset CrealityScan writes: top-level ``key: value``
pairs and block lists of scalars. Lines it does not understand (a nested
mapping under ``combinations``, say) are kept in ``_unparsed`` rather than
failing, because the session list is all the bridge needs.
"""

from __future__ import annotations


def _scalar(text: str):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    if text == "[]":
        return []
    if text == "{}":
        return {}
    if text.startswith("[") and text.endswith("]"):
        return [_scalar(part) for part in text[1:-1].split(",") if part.strip()]
    if text in ("~", "null"):
        return None
    return text


def parse_obp(text: str) -> dict:
    """Parse the text of a project.obp file into a dict."""
    out: dict = {}
    unparsed: list[str] = []
    key = None                      # the top-level key whose block we are inside
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace() and not line.startswith("-"):
            name, sep, value = line.partition(":")
            if not sep:
                unparsed.append(raw)
                key = None
                continue
            name, value = name.strip(), value.strip()
            if value:
                out[name] = _scalar(value)
                key = None
            else:
                out[name] = []      # a block follows: assume a list until shown otherwise
                key = name
            continue
        item = line.strip()
        if key is None:
            unparsed.append(raw)
        elif item in ("[]", "{}"):
            pass                    # `combinations:` then `  []` on the next line
        elif item == "-" or item.startswith("- "):
            if isinstance(out[key], list):
                out[key].append(_scalar(item[1:]))
            else:
                unparsed.append(raw)
        else:
            unparsed.append(raw)
    if unparsed:
        out["_unparsed"] = unparsed
    return out


def read_obp(path) -> dict:
    with open(path, encoding="utf-8", errors="replace") as f:
        return parse_obp(f.read())
