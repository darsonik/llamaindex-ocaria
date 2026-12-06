from pathlib import Path

from cloud.parser.parsedoc import DocumentParser

BASE_DIR = Path(__file__).resolve().parent
INPUT_PDF = BASE_DIR / "docs" / "uber-earnings.pdf"
MARKDOWN_OUT = BASE_DIR / "output" / "uber-earnings.md"
TEXT_OUT = BASE_DIR / "output" / "uber-earnings.txt"
JSON_OUT = BASE_DIR / "output" / "uber-earnings.json"


def main() -> None:
    """Parse docs/uber-earnings.pdf with custom output/processing options and save results."""
    parser = DocumentParser()
    result = parser.parse_to_files(
        INPUT_PDF,
        tier="agentic",
        version="latest",
        output_options={
            "markdown": {"tables": {"output_tables_as_markdown": True}},
            "images_to_save": ["screenshot"],
        },
        processing_options={
            "ocr_parameters": {"languages": ["en"]},
        },
        expand=["text", "markdown", "items", "images_content_metadata"],
        markdown_path=MARKDOWN_OUT,
        text_path=TEXT_OUT,
        json_path=JSON_OUT,
    )
    print(
        f"Parsed {INPUT_PDF.name}: "
        f"{len(DocumentParser.extract_markdown(result))} chars markdown -> {MARKDOWN_OUT}, "
        f"{len(DocumentParser.extract_text(result))} chars text -> {TEXT_OUT}, "
        f"json -> {JSON_OUT}"
    )


if __name__ == "__main__":
    main()
