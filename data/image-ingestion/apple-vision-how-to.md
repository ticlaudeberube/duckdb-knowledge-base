# Apple Vision OCR How-To

Use `apple-vision-to-markdown.py` to extract text from a PNG or JPG image on macOS
with Apple Vision. The script writes plain-text Markdown and does not use an Ollama
vision model.

## Requirements

- macOS
- Python dependencies installed with `uv sync`
- A valid PNG or JPG image

## Basic usage

Run the script from the repository root:

```bash
uv run data/image-ingestion/apple-vision-to-markdown.py data/image-ingestion/image-test.png
```

By default, output is written beside the source image:

```text
apple-vision-image-test.md
```

## Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `image` | Input PNG or JPG path | Required |
| `-o`, `--output` | Custom output Markdown path | `apple-vision-<filename>.md` |
| `-l`, `--languages` | Apple Vision locale preferences; short codes are normalized | `fr-FR en-US` |
| `--recognition` | Recognition mode: `fast` or `accurate` | `fast` |
| `-h`, `--help` | Print the command help | - |

## Accurate OCR example

```bash
uv run data/image-ingestion/apple-vision-to-markdown.py \
  data/image-ingestion/image-test.png \
  --languages en-US fr-FR \
  --recognition accurate \
  --output data/image-ingestion/apple-vision-output.md
```

## Notes

- Apple Vision OCR recognizes visible text; it does not describe charts or diagrams.
- Raw Apple Vision OCR commonly contains scraped UI text such as menus, toolbars,
  labels, icons, status text, and repeated navigation. This noise can dilute the
  embedding vector representation and reduce retrieval relevance.
- Review and clean extracted Markdown before indexing. Remove duplicate navigation,
  UI controls, and unrelated on-screen text while preserving the image's headings,
  document text, labels, and structured content.
- The text cleaner is not a layout engine. If the raw OCR is already clean, the
  cleaned result may be visually similar. Use it for removing UI noise and adding
  obvious Markdown structure; compare it with the raw file before indexing.
- The script removes common UI noise and Markdown code fences from model output.
- Use `accurate` when text is small or the image quality is low.
- Use `fast` for quick extraction from clear screenshots or documents.
- The script accepts `.png` and `.jpg`; it validates the file but does not validate
  the extension.

## Clean Apple Vision OCR with a text model

After Apple Vision produces raw Markdown, remove UI noise with a local Ollama
text model:

```bash
cd data/image-ingestion
uv run clean-apple-vision-with-model.py \
  apple-vision-output.md \
  --model llama3.1:8b \
  --output cleaned-apple-vision-output-cleaned.md
```

The cleaner preserves facts, numbers, names, tables, headings, and reading order.
It does not verify OCR against the source image; review uncertain output before
adding it to the ingestion folder.
The default cleaner model is `llama3.1:8b`. `qwen2.5:3b` is faster but may
preserve the raw layout too closely and vary between runs.
