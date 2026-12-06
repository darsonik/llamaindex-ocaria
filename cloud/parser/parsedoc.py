from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from llama_cloud import LlamaCloud, omit
from llama_cloud.types import FileCreateResponse, ParsingGetResponse, parsing_create_params

ParsingTier = Literal["fast", "cost_effective", "agentic", "agentic_plus"]
OutputOptionsType = parsing_create_params.OutputOptions | Mapping[str, Any]
ProcessingOptionsType = parsing_create_params.ProcessingOptions | Mapping[str, Any]
InputOptionsType = parsing_create_params.InputOptions | Mapping[str, Any]
AgenticOptionsType = parsing_create_params.AgenticOptions | Mapping[str, Any]
PageRangesType = parsing_create_params.PageRanges | Mapping[str, Any]


class DocumentParser:
    """Wrapper around LlamaCloud for uploading and parsing documents."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        tier: ParsingTier | str = "agentic",
        version: str = "latest",
        expand: Sequence[str] = ("markdown_full", "text_full"),
        output_options: OutputOptionsType | None = None,
        processing_options: ProcessingOptionsType | None = None,
        input_options: InputOptionsType | None = None,
        agentic_options: AgenticOptionsType | None = None,
        page_ranges: PageRangesType | None = None,
    ) -> None:
        """Initialize the parser client and default parsing options."""
        if api_key is None:
            load_dotenv()
            resolved_key = os.getenv("LLAMA_CLOUD_API") or os.getenv("LLAMA_CLOUD_API_KEY")
        else:
            resolved_key = api_key

        if not resolved_key:
            raise ValueError(
                "LlamaCloud API key not found. Pass `api_key` or set `LLAMA_CLOUD_API` in your environment."
            )

        self.client = LlamaCloud(api_key=resolved_key)
        self.tier = tier
        self.version = version
        self.expand = list(expand)
        self.output_options = output_options
        self.processing_options = processing_options
        self.input_options = input_options
        self.agentic_options = agentic_options
        self.page_ranges = page_ranges

    @staticmethod
    def _resolve_option(override: Any, default: Any) -> Any:
        """Return override, falling back to default, or LlamaCloud's omit sentinel."""
        value = override if override is not None else default
        return value if value is not None else omit

    @staticmethod
    def _extract_content(
        result: ParsingGetResponse,
        full_attr: str,
        paged_attr: str,
        page_attr: str,
    ) -> str:
        """Extract full text/markdown or join page-level chunks when only paged fields are expanded."""
        full_value = getattr(result, full_attr, None)
        if full_value is not None:
            return full_value

        paged = getattr(result, paged_attr, None)
        if paged is not None and getattr(paged, "pages", None):
            chunks = [
                getattr(page, page_attr)
                for page in paged.pages
                if getattr(page, page_attr, None) is not None
            ]
            return "\n\n".join(chunks)

        return ""

    @classmethod
    def extract_markdown(cls, result: ParsingGetResponse) -> str:
        """Return markdown from `markdown_full` or joined `markdown.pages`."""
        return cls._extract_content(result, "markdown_full", "markdown", "markdown")

    @classmethod
    def extract_text(cls, result: ParsingGetResponse) -> str:
        """Return plain text from `text_full` or joined `text.pages`."""
        return cls._extract_content(result, "text_full", "text", "text")

    def upload(self, file_path: str | Path, *, purpose: str = "parse") -> FileCreateResponse:
        """Upload a local file to LlamaCloud and return the created file object."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return self.client.files.create(file=path, purpose=purpose)

    def parse_file_id(
        self,
        file_id: str,
        *,
        tier: ParsingTier | str | None = None,
        version: str | None = None,
        expand: Sequence[str] | None = None,
        output_options: OutputOptionsType | None = None,
        processing_options: ProcessingOptionsType | None = None,
        input_options: InputOptionsType | None = None,
        agentic_options: AgenticOptionsType | None = None,
        page_ranges: PageRangesType | None = None,
        **kwargs: Any,
    ) -> ParsingGetResponse:
        """Parse an already-uploaded LlamaCloud file by its ID."""
        return self.client.parsing.parse(
            file_id=file_id,
            tier=tier or self.tier,
            version=version or self.version,
            expand=list(expand) if expand is not None else self.expand,
            output_options=self._resolve_option(output_options, self.output_options),
            processing_options=self._resolve_option(processing_options, self.processing_options),
            input_options=self._resolve_option(input_options, self.input_options),
            agentic_options=self._resolve_option(agentic_options, self.agentic_options),
            page_ranges=self._resolve_option(page_ranges, self.page_ranges),
            **kwargs,
        )

    def parse(
        self,
        file_path: str | Path,
        *,
        tier: ParsingTier | str | None = None,
        version: str | None = None,
        expand: Sequence[str] | None = None,
        output_options: OutputOptionsType | None = None,
        processing_options: ProcessingOptionsType | None = None,
        input_options: InputOptionsType | None = None,
        agentic_options: AgenticOptionsType | None = None,
        page_ranges: PageRangesType | None = None,
        **kwargs: Any,
    ) -> ParsingGetResponse:
        """Upload a local file and parse it with LlamaCloud."""
        file_obj = self.upload(file_path)
        return self.parse_file_id(
            file_id=file_obj.id,
            tier=tier,
            version=version,
            expand=expand,
            output_options=output_options,
            processing_options=processing_options,
            input_options=input_options,
            agentic_options=agentic_options,
            page_ranges=page_ranges,
            **kwargs,
        )

    @classmethod
    def save_result(
        cls,
        result: ParsingGetResponse,
        *,
        markdown_path: str | Path | None = "output.md",
        text_path: str | Path | None = "output.txt",
        json_path: str | Path | None = None,
    ) -> None:
        """Persist markdown, plain text, and optional JSON from a parse result to disk."""
        outputs: list[tuple[str | Path | None, str]] = [
            (markdown_path, cls.extract_markdown(result)),
            (text_path, cls.extract_text(result)),
        ]
        if json_path is not None:
            json_content = (
                result.model_dump_json(indent=2)
                if hasattr(result, "model_dump_json")
                else json.dumps(result, indent=2, default=str)
            )
            outputs.append((json_path, json_content))

        for target, content in outputs:
            if target is None:
                continue
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    def parse_to_files(
        self,
        file_path: str | Path,
        *,
        markdown_path: str | Path | None = "output.md",
        text_path: str | Path | None = "output.txt",
        json_path: str | Path | None = None,
        tier: ParsingTier | str | None = None,
        version: str | None = None,
        expand: Sequence[str] | None = None,
        output_options: OutputOptionsType | None = None,
        processing_options: ProcessingOptionsType | None = None,
        input_options: InputOptionsType | None = None,
        agentic_options: AgenticOptionsType | None = None,
        page_ranges: PageRangesType | None = None,
        **kwargs: Any,
    ) -> ParsingGetResponse:
        """Upload, parse, and save the markdown, text, and optional JSON outputs to disk."""
        result = self.parse(
            file_path,
            tier=tier,
            version=version,
            expand=expand,
            output_options=output_options,
            processing_options=processing_options,
            input_options=input_options,
            agentic_options=agentic_options,
            page_ranges=page_ranges,
            **kwargs,
        )
        self.save_result(
            result,
            markdown_path=markdown_path,
            text_path=text_path,
            json_path=json_path,
        )
        return result


if __name__ == "__main__":
    parser = DocumentParser()
    result = parser.parse_to_files(
        "./document.pdf",
        markdown_path="output.md",
        text_path="output.txt",
    )
    print(
        f"Wrote {len(DocumentParser.extract_markdown(result))} chars of markdown, "
        f"{len(DocumentParser.extract_text(result))} chars of text"
    )
