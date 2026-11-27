
from pathlib import Path
from pypdf import PdfReader


def extract_text(file_path: str) -> str:
    """Extract text from a PDF or TXT document."""

    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".txt":
        return path.read_text(encoding="utf-8")

    if extension == ".pdf":
        reader = PdfReader(str(path))
        pages = []

        for page in reader.pages:
            pages.append(page.extract_text() or "")

        return "\n".join(pages)

    raise ValueError(
        "Unsupported file type. Use PDF or TXT."
    )
