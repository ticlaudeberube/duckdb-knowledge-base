import argparse
import os
from pathlib import Path

import ollama

CLEANING_PROMPT = """Clean Apple Vision OCR text for document indexing.

Remove UI-only noise such as menus, toolbars, navigation, buttons, icons,
status text, repeated labels, “EXPAND FOR ADDITIONAL NOTES,” and standalone
UI counts such as “7 Details.” Preserve document facts, headings, lists,
tables, names, numbers, dates, units, reading order, and structured layout.

Format the result as useful Markdown:
- Convert the main standalone title to an H1 heading.
- Convert clear section labels such as “Catalogs,” “Now that...,” and
  “Conclusion” to H2 headings.
- Convert a sequence of short labels such as environment names or workflow
  stages into a clean bullet or numbered list only when the source clearly
  indicates that grouping.
- Preserve conclusion bullets and add bullets to short repeated items only
  when they are clearly a list in the source.
- Repair obvious OCR line wrapping and insert normal paragraphs without
  changing the wording or meaning.

Do not invent or paraphrase missing text. If text is uncertain or unreadable,
leave it as-is or mark it as [UNCERTAIN]. Return cleaned Markdown only.
Do not add a title, preamble, explanation, or code fence.
Never wrap the result in ```markdown or any other code fence.
"""


def clean_model_output(cleaned: str) -> str:
    text = cleaned.strip()
    if text.startswith("```"):
        first_break = text.find("\n")
        if first_break >= 0:
            text = text[first_break + 1 :]
    if text.endswith("```"):
        text = text[:-3].rstrip()

    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.upper() == "EXPAND FOR ADDITIONAL NOTES":
            continue
        if stripped.upper().startswith("7 DETAILS"):
            continue
        kept.append(line)

    return "\n".join(kept).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean Apple Vision OCR Markdown with a local Ollama text model."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Apple Vision Markdown file to clean",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Cleaned Markdown path (default: <input-stem>-cleaned.md)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_CLEANER_MODEL", "llama3.1:8b"),
        help="Ollama text model (default: OLLAMA_CLEANER_MODEL or llama3.1:8b)",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama host (default: OLLAMA_HOST or http://localhost:11434)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"OCR Markdown file not found: {input_path}")

    raw_markdown = input_path.read_text(encoding="utf-8").strip()
    if not raw_markdown:
        raise ValueError(f"OCR Markdown file is empty: {input_path}")

    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else input_path.with_name(f"{input_path.stem}-cleaned.md")
    )

    try:
        response = ollama.Client(host=args.host).chat(
            model=args.model,
            options={"temperature": 0.0},
            messages=[
                {"role": "system", "content": CLEANING_PROMPT},
                {"role": "user", "content": raw_markdown},
            ],
        )
    except Exception as error:
        raise RuntimeError(
            f"Could not clean OCR text with Ollama model {args.model!r} "
            f"at {args.host}. Verify the model is installed."
        ) from error

    message = getattr(response, "message", None)
    cleaned = getattr(message, "content", None)
    if cleaned is None and isinstance(response, dict):
        cleaned = response.get("message", {}).get("content")
    if not isinstance(cleaned, str) or not cleaned.strip():
        raise RuntimeError(f"Ollama model {args.model!r} returned no cleaned Markdown.")

    cleaned = clean_model_output(cleaned)
    if not cleaned:
        raise RuntimeError(f"Ollama model {args.model!r} returned no cleaned Markdown.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cleaned + "\n", encoding="utf-8")
    print(f"Wrote cleaned Markdown to {output_path}")


if __name__ == "__main__":
    main()
