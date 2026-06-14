"""把文字稿/会议纪要导出为 .docx（Word）文件。"""

from __future__ import annotations

import io

from docx import Document


def text_to_docx_bytes(title: str, body: str) -> bytes:
    """把纯文本/Markdown 文本写入一个简单的 Word 文档并返回字节。

    这里做轻量级 Markdown 处理：'# '、'## '、'### ' 转为标题，其余按段落。
    """
    doc = Document()
    doc.add_heading(title, level=0)
    for raw_line in body.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.lstrip().startswith(("- ", "* ")):
            doc.add_paragraph(line.lstrip()[2:].strip(), style="List Bullet")
        else:
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
