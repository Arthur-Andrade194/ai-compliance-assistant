"""Build the DORA index ahead of time, so the app starts without embedding the PDF.

Run this as part of the deploy build: python build_index.py
"""

import os

from openai import OpenAI

import dora_index


def main():
    index = dora_index.load_or_build_index(
        OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    )

    if not dora_index.INDEX_PATH.is_file():
        raise SystemExit(f"The index was not saved to {dora_index.INDEX_PATH}.")

    action = "Reused" if index["reused"] else "Built"
    print(
        f"{action} the DORA index: {len(index['document_chunks'])} chunks, "
        f"{dora_index.INDEX_PATH}"
    )


if __name__ == "__main__":
    main()
