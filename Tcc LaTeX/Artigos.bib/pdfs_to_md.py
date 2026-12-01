from pathlib import Path

import pymupdf4llm


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR
OUTPUT_DIR = SCRIPT_DIR.parent.parent / "Artigos-Referencias"


def convert_pdf_to_markdown(pdf_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    markdown = pymupdf4llm.to_markdown(str(pdf_path))

    output_path = output_dir / f"{pdf_path.stem}.md"
    output_path.write_text(markdown, encoding="utf-8")

    print(f"Convertido: {pdf_path.name} -> {output_path}")


def main() -> None:
    pdf_files = sorted(INPUT_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"Nenhum PDF encontrado em: {INPUT_DIR}")
        return

    for pdf_path in pdf_files:
        convert_pdf_to_markdown(pdf_path, OUTPUT_DIR)


if __name__ == "__main__":
    main()