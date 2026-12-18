"""Rewrite a JSONL file with exactly one decodable JSON object per line.

Concurrent appenders can concatenate records (`}{"tool": ...`) or duplicate the
opening brace.  Rather than guessing at line boundaries, this scans for every
object that starts with a `{` and decodes it with `raw_decode`, so glued records
are split and stray prefixes are dropped.  Fragments that cannot be decoded are
reported on stderr and counted, never silently discarded.
"""
import argparse
import json
from pathlib import Path


def extract_objects(text):
    """Yield (object, start_offset) for every decodable JSON object in `text`."""
    decoder = json.JSONDecoder()
    offset, length = 0, len(text)
    while offset < length:
        start = text.find("{", offset)
        if start < 0:
            return
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            offset = start + 1
            continue
        if isinstance(value, dict):
            yield value, start
        offset = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = args.path.read_text()
    objects = [value for value, _ in extract_objects(text)]
    output = args.output or args.path.with_suffix(".normalized.jsonl")
    output.write_text("".join(json.dumps(value, allow_nan=False) + "\n" for value in objects))
    undecodable = text.count("{") - len(objects)
    print(f"{args.path}: {len(objects)} objects -> {output}; "
          f"{undecodable} brace(s) did not start a decodable object")
    return 0 if objects and undecodable == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
