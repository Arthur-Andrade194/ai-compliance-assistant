"""Build the search indexes ahead of time, so the app starts without embedding anything.

Run this as part of the deploy build: python build_index.py
"""

import os
from itertools import chain

from openai import OpenAI

import search_index
from regulations import REGULATIONS


def main():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    for regulation in chain.from_iterable(REGULATIONS.values()):
        index = search_index.load_or_build_index(client, regulation)
        path = search_index.index_path(regulation)
        if not path.is_file():
            raise SystemExit(f"The index was not saved to {path}.")

        action = "Reused" if index["reused"] else "Built"
        print(
            f"{action} the {regulation.label} index ({regulation.language}): "
            f"{len(index['document_chunks'])} chunks, {path}"
        )


if __name__ == "__main__":
    main()
