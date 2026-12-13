"""After building the Jekyll site, run with CazzKB's Python interpreter and the CazzKB repository as argument.

The browser looks up additive BM25 scores exported by the original index.
Only selected prose paragraphs from public blog posts enter the example.
"""
import json
from pathlib import Path
from html import unescape
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "backend"))
from app.retrieval.bm25_index import BM25Index, _tokenize


def terms(text):
    # Provide word boundaries for the whitespace tokenizer in BM25Index.
    for word in re.findall(r"[a-z0-9_]+|[一-鿿]+", text.lower()):
        if "一" <= word[0] <= "鿿":
            for i in range(len(word)-1):
                yield word[i:i+2]
        elif len(word) > 1:
            yield word


def paragraphs(source):
    body = source.read_text(encoding="utf8").split("---", 2)[-1]
    body = re.sub(r"^~~~.*?^~~~|^\x60{3}.*?^\x60{3}", "\n\n", body, flags=re.M | re.S)
    heading = ""
    for block in re.split(r"\n\s*\n", body):
        block = block.strip()
        if block.startswith("## "):
            heading = block[3:].strip()
            continue
        if not heading or re.search(r"文献|总结|结语|引言|参考|链接", heading):
            continue
        if re.search(r'http|[<>{}|$#\[\]]|^[-\d*]+[. ]|^---', block):
            continue
        text = re.sub(r"[\x60*]", "", block).strip("> ").replace("\n", " ")
        if 36 <= len(text) <= 216 and text[-1] in "。？！" and "@" not in text:
            yield heading, text


index = BM25Index()
vocabulary, docs = set(), []
for source in sorted((ROOT / "_posts").glob("*.md")):
    if not re.search(r"-(cazzai-|cazzsegmentator-|rag-|cazzkb-)", source.name):
        continue
    year, month, day, slug = source.stem.split("-", 3)
    url = f"/{year}/{month}/{day}/{slug}/"
    html = (ROOT / "_site" / url.lstrip("/") / "index.html").read_text(encoding="utf8")
    anchors = {
        unescape(re.sub(r"<.*?>", "", label)).replace("”", '"').replace("“", '"'): anchor
        for anchor, label in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', html)
    }
    for heading, text in paragraphs(source):
        words = " ".join(terms(text))
        if not words.strip():
            continue
        index.add(str(len(docs)), words)
        vocabulary.update(_tokenize(words))
        docs.append([url, heading, text, anchors[heading]])
index.build()
postings = {}
for token in sorted(vocabulary):
    hits = index.search(token, len(docs))
    if hits:
        postings[token] = [[int(r.chunk_id), round(r.score, 8)] for r in hits]
for query in ("ROI 裁剪", "语音助手", "BM25", "向量检索"):
    scores = {}
    for token in terms(query):
        for i, score in postings.get(token, []):
            scores[i] = scores.get(i, 0) + score
    order = sorted(scores, key=lambda i: (-scores[i], i))
    actual = index.search(" ".join(terms(query)))
    assert order and order[:3] == [int(x.chunk_id) for x in actual[:3]]
    print(query, len(order), docs[order[0]][1:])
output = ROOT / "assets/images/showcase/labs/passages.json"
data = {"docs": docs, "terms": postings}
print(len(docs), "passages from", len({d[0] for d in docs}), "articles")
output.write_bytes(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())
