"""
文献处理→抽取→写入 Neo4j 的最小可跑脚本。
依赖：
  - pymupdf (fitz) 用于 PDF 解析
  - neo4j Python driver 用于图数据库写入
  - 仓库内的 codekgc_simple.codekgc 进行 LLM 抽取

用法示例：
  python extract_pipeline.py ^
    --pdf_path data/sample.pdf ^
    --doc_id paper_001 ^
    --config_path config_academic.json ^
    --neo4j_uri bolt://localhost:7687 ^
    --neo4j_user neo4j ^
    --neo4j_password password
"""
import argparse
import re
from typing import List, Dict, Any, Tuple

import fitz  # PyMuPDF
from neo4j import GraphDatabase

from codekgc_simple import codekgc


def normalize_sentence(text: str) -> str:
    """Normalize whitespace and common punctuation quirks."""
    text = text.replace("\u3000", " ")  # full-width space to half-width
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """Rough sentence splitter for Chinese/English mixed text."""
    parts = re.split(r"([。！？!?\.])", text)
    sentences = []
    for seg, punc in zip(parts[0::2], parts[1::2]):
        sent = normalize_sentence(seg + punc)
        if sent:
            sentences.append(sent)
    return sentences


def pdf_to_paragraphs(
    pdf_path: str,
    doc_id: str,
    window_size: int = 5,
    min_len: int = 10,
    max_len: int = 1200,
) -> List[Dict[str, Any]]:
    """
    Extract paragraphs from PDF pages, grouping sentences in windows.
    Keeps page number and paragraph index for traceability.
    """
    doc = fitz.open(pdf_path)
    paragraphs: List[Dict[str, Any]] = []
    para_idx = 0

    for page_num, page in enumerate(doc, start=1):
        raw_text = page.get_text("text")
        # Simple header/footer removal: drop pure page-number lines
        lines = [ln for ln in raw_text.splitlines() if not re.match(r"^\s*\d+\s*$", ln)]
        page_text = "\n".join(lines)

        sentences = split_sentences(page_text)
        for i in range(0, len(sentences), window_size):
            chunk = " ".join(sentences[i : i + window_size]).strip()
            if not chunk:
                continue
            if len(chunk) < min_len or len(chunk) > max_len:
                continue
            paragraphs.append(
                {
                    "doc_id": doc_id,
                    "page": page_num,
                    "para_idx": para_idx,
                    "text": chunk,
                }
            )
            para_idx += 1

    return paragraphs


def parse_extract_output(output: str) -> List[Tuple[str, str, str]]:
    """
    Parse the LLM output that contains Extract([...]) and return triples.
    Expect format like: extract = Extract([("H", "R", "T"), ...])
    """
    # Remove markdown code fences if present
    output = output.replace("```python", "").replace("```", "").strip()

    match = re.search(r"Extract\(\[(.*)\]\)", output, re.S)
    if not match:
        return []
    body = match.group(1)
    # Replace smart quotes if any and evaluate safely
    body = body.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    try:
        import ast

        triples = ast.literal_eval(f"[{body}]")
    except Exception:
        return []
    cleaned = []
    for item in triples:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue
        h, r, t = [normalize_sentence(str(x)) for x in item]
        if h and r and t:
            cleaned.append((h, r, t))
    return cleaned


class Neo4jWriter:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def upsert_triple(self, triple: Tuple[str, str, str], meta: Dict[str, Any]):
        h, r, t = triple
        with self.driver.session() as session:
            session.execute_write(self._merge_triple, h, r, t, meta)

    @staticmethod
    def _merge_triple(tx, h: str, r: str, t: str, meta: Dict[str, Any]):
        tx.run(
            """
            MERGE (h:Entity {name: $h})
            MERGE (t:Entity {name: $t})
            MERGE (h)-[rel:Relation {type: $r}]->(t)
            SET rel += $meta, h += $meta, t += $meta
            """,
            h=h,
            t=t,
            r=r,
            meta={
                "doc_id": meta.get("doc_id"),
                "page": meta.get("page"),
                "para_idx": meta.get("para_idx"),
            },
        )


def run_extraction(
    paragraphs: List[Dict[str, Any]],
    config_path: str,
    neo4j_writer: Neo4jWriter,
):
    for para in paragraphs:
        try:
            result = codekgc(
                config_path=config_path,
                input_text=para["text"],
                return_prompt=False,
                verbose=False,  # show prompt/result from codekgc
            )
            # Show raw model output for inspection
            print("=== RAW MODEL OUTPUT START ===")
            print(result)
            print("=== RAW MODEL OUTPUT END ===")
            triples = parse_extract_output(result)
            for tri in triples:
                neo4j_writer.upsert_triple(tri, para)
            print(f"[OK] page={para['page']} para={para['para_idx']} triples={len(triples)}")
        except Exception as e:
            print(f"[ERR] page={para['page']} para={para['para_idx']}: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description="PDF → KG extraction pipeline")
    parser.add_argument("--pdf_path", required=True, help="Path to input PDF")
    parser.add_argument("--doc_id", required=True, help="Document ID to tag triples")
    parser.add_argument("--config_path", default="config_academic.json", help="Config for codekgc")
    parser.add_argument("--neo4j_uri", default="bolt://localhost:7687", help="Neo4j bolt URI")
    parser.add_argument("--neo4j_user", default="neo4j", help="Neo4j username")
    parser.add_argument("--neo4j_password", required=True, help="Neo4j password")
    parser.add_argument("--window_size", type=int, default=5, help="Sentences per paragraph window")
    parser.add_argument("--min_len", type=int, default=10, help="Minimum paragraph length")
    parser.add_argument("--max_len", type=int, default=1200, help="Maximum paragraph length")
    args = parser.parse_args()

    paragraphs = pdf_to_paragraphs(
        pdf_path=args.pdf_path,
        doc_id=args.doc_id,
        window_size=args.window_size,
        min_len=args.min_len,
        max_len=args.max_len,
    )
    if not paragraphs:
        print("No paragraphs found. Check PDF parsing or adjust window/length params.")
        return

    writer = Neo4jWriter(args.neo4j_uri, args.neo4j_user, args.neo4j_password)
    try:
        run_extraction(paragraphs, args.config_path, writer)
    finally:
        writer.close()


if __name__ == "__main__":
    main()

