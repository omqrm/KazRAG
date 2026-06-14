from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_document(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()

    if suffix == ".txt":
        return TextLoader(str(file_path), encoding="utf-8").load()

    if suffix == ".docx":
        return _load_docx(file_path)

    raise ValueError(f"Unsupported file type: {suffix}")


def _load_docx(file_path: Path) -> list[Document]:
    """
    Умный загрузчик docx:
    - Таблицы: каждая строка = отдельный Document
    - Обычный текст: параграфы объединяются в один Document
    """
    try:
        from docx import Document as DocxDocument
    except ImportError:
        raise ImportError("pip install python-docx")

    doc = DocxDocument(str(file_path))
    documents = []
    source = file_path.name

    prose_lines = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            prose_lines.append(text)

    if prose_lines:
        documents.append(Document(
            page_content="\n".join(prose_lines),
            metadata={"source": source, "type": "prose"}
        ))

    for table_idx, table in enumerate(doc.tables):
        headers = [cell.text.strip() for cell in table.rows[0].cells]

        for row_idx, row in enumerate(table.rows[1:], start=1):
            cells = [cell.text.strip() for cell in row.cells]

            unique_cells = []
            seen = set()
            for cell in cells:
                if cell not in seen:
                    unique_cells.append(cell)
                    seen.add(cell)

            if not any(unique_cells):
                continue

            row_parts = []
            for header, value in zip(headers, unique_cells):
                if value:
                    row_parts.append(f"{header}: {value}" if header else value)

            row_text = "\n".join(row_parts)

            documents.append(Document(
                page_content=row_text,
                metadata={
                    "source": source,
                    "type": "table_row",
                    "table": table_idx,
                    "row": row_idx,
                }
            ))

    return documents if documents else [
        Document(page_content="", metadata={"source": source})
    ]