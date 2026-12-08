from pathlib import Path

import ollama

SCRIPT_DIR = Path(__file__).resolve().parent
IMAGE_PATH = SCRIPT_DIR / "image-test.png"
OUTPUT_PATH = SCRIPT_DIR / f"{IMAGE_PATH.stem}.md"

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

response = ollama.chat(
    model="qwen3-vl:2b",
    options={"temperature": 0.0},
    messages=[
        {
            "role": "user",
            "content": (
                "Extract all text from this image as clean Markdown. "
                "Organize diagram boxes into a structured list, fix any spacing "
                "or character errors, and omit UI buttons."
            ),
            "images": [str(IMAGE_PATH)],
        }
    ],
)

markdown = response["message"]["content"]
OUTPUT_PATH.write_text(markdown, encoding="utf-8")
print(f"Wrote Markdown to {OUTPUT_PATH}")
