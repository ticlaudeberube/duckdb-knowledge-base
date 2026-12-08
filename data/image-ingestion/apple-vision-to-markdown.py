import argparse
import platform
from pathlib import Path

LANGUAGE_LOCALE_DEFAULTS = {
    "ar": "ar-SA",
    "cs": "cs-CZ",
    "da": "da-DK",
    "de": "de-DE",
    "en": "en-US",
    "es": "es-ES",
    "fr": "fr-FR",
    "it": "it-IT",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "nl": "nl-NL",
    "no": "nb-NO",
    "pl": "pl-PL",
    "pt": "pt-BR",
    "ro": "ro-RO",
    "ru": "ru-RU",
    "sv": "sv-SE",
    "th": "th-TH",
    "tr": "tr-TR",
    "uk": "uk-UA",
    "vi": "vi-VT",
    "zh": "zh-Hans",
}


def normalize_languages(languages: list[str]) -> list[str]:
    normalized = []
    for language in languages:
        value = language.strip()
        if not value:
            continue
        normalized.append(LANGUAGE_LOCALE_DEFAULTS.get(value.lower(), value))
    if not normalized:
        raise ValueError("At least one OCR language is required.")
    return list(dict.fromkeys(normalized))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract text from an image with Apple Vision OCR."
    )
    parser.add_argument("image", type=Path, help="PNG or JPG image to process")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output Markdown file (default: apple-vision-<filename>.md)",
    )
    parser.add_argument(
        "-l",
        "--languages",
        nargs="+",
        default=["fr-FR", "en-US"],
        help="Apple Vision language preferences (default: fr-FR en-US)",
    )
    parser.add_argument(
        "--recognition",
        choices=("fast", "accurate"),
        default="fast",
        help="OCR recognition level (default: fast)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if platform.system() != "Darwin":
        raise RuntimeError("Apple Vision OCR is available only on macOS.")

    try:
        from ocrmac import ocrmac
    except ImportError as error:
        raise RuntimeError("Install project dependencies with `uv sync`.") from error

    languages = normalize_languages(args.languages)
    try:
        annotations = ocrmac.OCR(
            str(image_path),
            recognition_level=args.recognition,
            language_preference=languages,
        ).recognize()
    except TypeError:
        annotations = ocrmac.OCR(
            str(image_path),
            recognition_level=args.recognition,
        ).recognize()

    lines = [
        str(text).strip()
        for text, _confidence, _box in annotations
        if isinstance(text, str) and str(text).strip()
    ]
    markdown = "\n".join(lines)

    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else image_path.with_name(f"apple-vision-{image_path.stem}.md")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown + ("\n" if markdown else ""), encoding="utf-8")
    print(f"Wrote Apple Vision OCR text to {output_path}")


if __name__ == "__main__":
    main()
