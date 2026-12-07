# FILE MAP — data_pipeline/text_extraction.py
#
# Vai trò: chuyển file `.txt`, `.docx`, `.pdf` thành raw text trước parser.
# `extract_text()` là entry point được dùng bởi preview và ingestion worker;
# `extract_text_from_legacy_doc()` là nhánh hỗ trợ format cũ.
#
# Trạng thái lỗi: file không hỗ trợ hoặc không đọc được sẽ raise để preview trả
# lỗi/worker ghi job failed; file rỗng không tạo document hợp lệ. File gốc vẫn
# được upload MinIO ở pipeline sau khi parse thành công.

from __future__ import annotations

from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


def extract_text_from_legacy_doc(file_path: str) -> str:
    if platform.system() != "Windows":
        raise ValueError("Legacy .doc extraction is only supported on Windows hosts.")

    if shutil.which("powershell") is None:
        raise RuntimeError("PowerShell is required to extract legacy .doc files.")

    path = Path(file_path)
    temp_dir = Path(tempfile.mkdtemp(prefix="legacy-doc-"))
    output_path = temp_dir / f"{path.stem}.txt"
    safe_input = str(path.resolve()).replace("'", "''")
    safe_output = str(output_path.resolve()).replace("'", "''")
    command = (
        "$word = $null; $document = $null; "
        "try { "
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        f"$document = $word.Documents.Open('{safe_input}', $false, $true); "
        f"$document.SaveAs([ref] '{safe_output}', [ref] 7); "
        "} finally { "
        "if ($document -ne $null) { $document.Close() | Out-Null } "
        "if ($word -ne $null) { $word.Quit() | Out-Null } "
        "}"
    )

    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            check=True,
            capture_output=True,
            text=True,
        )
        return output_path.read_text(encoding="utf-16", errors="ignore")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def extract_text(file_path: str) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".doc":
        return extract_text_from_legacy_doc(str(path))

    if suffix == ".docx":
        import docx

        document = docx.Document(path)
        return "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())

    if suffix == ".pdf":
        try:
            import pdfplumber
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise RuntimeError("pdfplumber is required to parse PDF files.") from exc

        with pdfplumber.open(path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n".join(page for page in pages if page.strip())

    if suffix == ".txt":
        return path.read_text(encoding="utf-8")

    raise ValueError(f"Unsupported file type: {suffix}")
