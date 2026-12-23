#!/usr/bin/env python3
"""Build the static practice site (``index.html`` + ``de/``) from the ZYZ PDFs.

    pip install pymupdf pillow
    python3 Script/build_site.py

Every PDF has a consistent layout (italic instructions, bold question numbers, bold
option letters), so the parser works from font styles and positions instead of plain text.
The answer pages are pictures in Chinese and are left out. What they hold comes from three files:
``Script/answers.json`` (marking), ``Script/explanations.json`` (for each question the sentences
of the passage that prove the answer, ``q``, and a short reason in English, ``x``) and
``Script/topics.json`` (the English topic shown under a title that
does not say it already).

Output:
    de/data/<id>.json   one test (passage, question groups, answers)
    de/img/<id>-*.webp  diagrams
    de/list.json        the catalogue shown on the home page
"""
from __future__ import annotations

import html
import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "de"
ANSWERS = ROOT / "Script" / "answers.json"
EXPLANATIONS = ROOT / "Script" / "explanations.json"
TOPICS = ROOT / "Script" / "topics.json"

ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv"]
DASH = r"[-–—]"
HEADER = re.compile(rf"^Questions?\s+(\d+)(?:\s*(?:{DASH}|and)\s*(\d+))?\s*$")
# "17 ______", "(17) ......", or a number directly followed by blanks
# Section headers whose question range is a typo in the source PDF
RANGE_FIX = {
    ("p1-29", 1, 7): (1, 8), ("p3-123", 27, 31): (27, 32), ("p3-132", 27, 31): (27, 33),
    ("p3-179", 31, 35): (31, 36), ("p3-162", 36, 40): (37, 40), ("p3-204", 32, 36): (32, 35),
}
BLANK = re.compile(r"[_＿]{3,}|\.{4,}|…{2,}")
GAP = re.compile(r"\(?\b(\d{1,2})\)?[\s\u00a0]*[$£€]?\s*(?:[_＿]{2,}|[.…·]{3,})")


# ---------------------------------------------------------------- text extraction
class Line:
    def __init__(self, page: int, spans: list[dict]):
        self.page = page
        self.spans = sorted(spans, key=lambda s: s["x0"])
        self.y = min(s["y"] for s in spans)
        self.x0 = self.spans[0]["x0"]
        self.x1 = max(s["x1"] for s in spans)
        self.size = max(s["size"] for s in spans)

    @property
    def text(self) -> str:
        out, prev = "", None
        for s in self.spans:
            if prev is not None and s["x0"] - prev > 2 and not out.endswith(" "):
                out += " "
            out += s["text"]
            prev = s["x1"]
        return re.sub(r"\s+", " ", out).strip()

    def all(self, key: str) -> bool:
        return all(s[key] for s in self.spans if s["text"].strip())

    def first_word_width(self) -> float:
        s = self.spans[0]
        word = s["text"].strip().split(" ")[0]
        return (s["x1"] - s["x0"]) * len(word) / max(1, len(s["text"].strip()))


def page_lines(page, number: int) -> list[Line]:
    spans = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for s in line["spans"]:
                text = s["text"].replace("\u00a0", " ").replace("\u200b", "")
                if not text.strip():
                    continue
                font = s["font"]
                spans.append(dict(
                    text=text, x0=s["bbox"][0], x1=s["bbox"][2], y=s["origin"][1], size=s["size"],
                    b="Bold" in font or "Black" in font or bool(s["flags"] & 16),
                    i="Italic" in font or "Oblique" in font or bool(s["flags"] & 2),
                ))
    spans.sort(key=lambda s: (s["y"], s["x0"]))
    rows: list[list[dict]] = []
    for s in spans:
        if rows and abs(s["y"] - rows[-1][0]["y"]) <= 3:
            rows[-1].append(s)
        else:
            rows.append([s])
    return [Line(number, r) for r in rows]


def rich(spans: list[dict], keep_bold: bool = True, keep_italic: bool = True) -> str:
    """Spans -> HTML with <b>/<i>, merging neighbours that share a style."""
    out, prev = [], None
    for s in spans:
        text = s["text"]
        if prev is not None and s["x0"] - prev > 2:
            text = " " + text
        prev = s["x1"]
        style = (s["b"] and keep_bold, s["i"] and keep_italic)
        if out and (out[-1][0] == style or not text.strip()):
            out[-1][1] += text
        else:
            out.append([style, text])
    res = ""
    for (b, i), text in out:
        t = html.escape(re.sub(r"\s+", " ", text), quote=False)
        if t.strip():
            lead, core, tail = re.match(r"^(\s*)(.*?)(\s*)$", t, re.S).groups()
            core = f"<i>{core}</i>" if i else core
            core = f"<b>{core}</b>" if b else core
            t = lead + core + tail
        res += t
    return re.sub(r"\s+", " ", res).strip()


def join(parts: list[str]) -> str:
    text = ""
    for p in parts:
        if text and re.search(r"[A-Za-z]-$", text):
            text += p  # line-end hyphen in a compound word
        else:
            text += (" " if text else "") + p
    return text.replace("</b> <b>", " ").replace("</i> <i>", " ")


def strip_lead(line: Line, chars: int) -> list[dict]:
    """Drop the first `chars` characters (label + spaces) of a line, keeping styles."""
    out = []
    for s in line.spans:
        if chars > 0:
            n = min(chars, len(s["text"]))
            chars -= n
            rest = s["text"][n:]
            if not rest.strip():
                continue
            s = dict(s, text=rest.lstrip())
        out.append(s)
    return out


def lead(line: Line, pattern: str):
    """Match a bold label at the start of the line; return (label, remaining spans)."""
    s = line.spans[0]
    if not s["b"]:
        return None
    m = re.match(rf"^\s*({pattern})[.)]?(?=\s|$)\s*", s["text"])
    if not m:
        return None
    if m.end() == len(s["text"]) and len(line.spans) == 1:
        return m.group(1), []
    return m.group(1), strip_lead(line, m.end())


def fits_before(prev: Line, cur: Line, right: float) -> bool:
    """True if the first word of `cur` would have fitted on `prev`: a real line break."""
    return prev.x1 + cur.first_word_width() + 6 < right


# ---------------------------------------------------------------- passage
def parse_passage(lines: list[Line]) -> tuple[str, str, list[dict]]:
    title, sub, paras = [], [], []
    k = 0
    while k < len(lines) and lines[k].size > 13 and lines[k].all("b"):
        title.append(lines[k].text)
        k += 1
    while k < len(lines) and lines[k].all("i") and k < len(title) + 6:
        sub.append(rich(lines[k].spans, True, False))
        k += 1
    body = lines[k:]
    if not body:
        return join(title), join(sub), []
    left = min(l.x0 for l in body)
    right = max(l.x1 for l in body)
    gaps = [b.y - a.y for a, b in zip(body, body[1:]) if a.page == b.page and b.y - a.y > 8]
    pitch = min(median(gaps), 24) if gaps else 16
    cur, prev = None, None
    for l in body:
        lab = lead(l, "[A-N]")
        if lab and l.x0 > left + 12:
            lab = None
        if lab and not lab[1]:
            pass  # label alone on its line
        elif lab and l.spans[0]["b"] and len(l.spans) == 1 and l.all("b"):
            lab = None  # a bold heading that begins with "A ..."
        brk = prev is None or bool(lab)
        if prev is not None and not brk:
            if prev.page == l.page:
                brk = l.y - prev.y > pitch * 1.35
            else:
                brk = fits_before(prev, l, right)
        heading = l.all("b") and not lab and len(l.text) < 90
        if heading:
            if cur and cur.get("k") == "h" and not brk:
                cur["p"].append(rich(l.spans, False))
            else:
                cur = {"k": "h", "p": [rich(l.spans, False)]}
                paras.append(cur)
        elif brk or cur is None or cur.get("k") == "h":
            waiting = cur is not None and cur.get("l") and not cur["p"]
            if waiting:
                cur["p"].append(rich(l.spans))
            else:
                cur = {"p": []}
                if lab:
                    cur["l"] = lab[0]
                    if lab[1]:
                        cur["p"].append(rich(lab[1]))
                else:
                    cur["p"].append(rich(l.spans))
                paras.append(cur)
        else:
            cur["p"].append(rich(l.spans))
        prev = l
    res = []
    for p in paras:
        q = {k2: v for k2, v in p.items() if k2 != "p"}
        q["h"] = join(p["p"])
        if q["h"]:
            res.append(q)
    return join(title), join(sub), res


# ---------------------------------------------------------------- questions
def split_options(line: Line, pattern: str) -> list[tuple[str, list[dict]]]:
    """Read 'A light   B transparency   C age' as separate options."""
    starts = []
    for idx, s in enumerate(line.spans):
        if not s["b"]:
            continue
        m = re.match(rf"^\s*({pattern})[.)]?(?=\s|$)\s*", s["text"])
        if m and (idx == 0 or s["x0"] - line.spans[idx - 1]["x1"] > 8 or line.spans[idx - 1]["text"].endswith("  ")
                  or s["x0"] - line.spans[0]["x0"] > 60):
            starts.append((idx, m))
    if not starts or starts[0][0] != 0:
        return []
    res = []
    for n, (idx, m) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(line.spans)
        spans = line.spans[idx:end]
        rest = spans[0]["text"][m.end():]
        spans = ([dict(spans[0], text=rest)] if rest.strip() else []) + spans[1:]
        res.append((m.group(1), spans))
    return res


def next_label(options: list, roman: bool) -> str | None:
    seq = ROMAN if roman else [chr(65 + n) for n in range(20)]
    return seq[len(options)] if len(options) < len(seq) else None


def parse_list(lines: list[Line], roman: bool) -> tuple[str, list[list[str]]]:
    pat = "|".join(sorted(ROMAN, key=len, reverse=True)) if roman else "[A-N]"
    title, opts = [], []
    for l in lines:
        found = split_options(l, pat)
        if found:
            for lab, spans in found:
                opts.append([lab, [rich(spans, False)] if spans else [], l.y])
        elif not opts:
            title.append(rich(l.spans, False, False))
        else:
            opts[-1][1].append(rich(l.spans, False))
    order = {r: n for n, r in enumerate(ROMAN)} if roman else {chr(65 + n): n for n in range(20)}
    opts.sort(key=lambda o: order[o[0]])
    return " ".join(title), [[a, join(b)] for a, b, _ in opts]


def gap_blocks(lines: list[Line], nums: list[int]) -> list[dict]:
    if not lines:
        return []
    right = max(l.x1 for l in lines)
    # "Opabinia   • Five eyes": a heading and its first bullet share a line
    split = []
    for l in lines:
        at = next((n for n, s in enumerate(l.spans) if n and s["text"].strip().startswith("•")), None)
        if at and not l.spans[0]["text"].strip().startswith("•"):
            split += [Line(l.page, [dict(s, b=True) for s in l.spans[:at]]), Line(l.page, l.spans[at:])]
        else:
            split.append(l)
    lines = split
    blocks, prev, cur = [], None, None
    for l in lines:
        txt = l.text
        bullet = re.match(r"^\s*([•●▪·○o\uf0b7–-])(?=\s|$)\s*", l.spans[0]["text"]) if len(l.spans) > 1 or len(txt) > 1 else None
        centred = l.all("b") and l.size > 13
        bold = l.all("b") and not GAP.search(txt) and not re.fullmatch(r"\d+", txt)
        if bullet:
            kind = "li2" if bullet.group(1) in "–-○o" else "li"
            cur = {"k": kind, "p": [strip_lead(l, bullet.end())]}
            blocks.append(cur)
        elif centred or bold:
            kind = "t" if centred else "h"
            if cur and cur["k"] == kind and prev and l.page == prev.page and l.y - prev.y < 19:
                cur["p"].append(l.spans)
            else:
                cur = {"k": kind, "p": [l.spans]}
                blocks.append(cur)
        else:
            new = cur is None or cur["k"] in "th" or prev is None or fits_before(prev, l, right)
            if not new and l.page == prev.page and l.y - prev.y > 28:
                new = True
            if new and cur and cur["k"].startswith("li") and l.x0 > prev.x0 - 3 and not fits_before(prev, l, right):
                new = False
            if new:
                cur = {"k": "p", "p": [l.spans]}
                blocks.append(cur)
            else:
                cur["p"].append(l.spans)
        prev = l
    res = []
    for b in blocks:
        h = join([rich(s, b["k"] not in ("t", "h")) for s in b["p"]])
        res.append({"k": b["k"], "h": mark_gaps(h, nums)})
    return res


def mark_gaps(h: str, nums: list[int]) -> str:
    h = re.sub(r"</?b>", "", h)

    def sub(m):
        return f"{{{{{m.group(1)}}}}}" if int(m.group(1)) in nums else m.group(0)
    return GAP.sub(sub, h)


def crop(doc, page: int, y0: float, y1: float, dest: Path, x0=None, x1=None, width=1400) -> None:
    p = doc[page]
    r = p.rect
    clip = pymupdf.Rect(30 if x0 is None else x0, max(0, y0), r.width - 30 if x1 is None else x1, min(r.height, y1))
    pix = p.get_pixmap(clip=clip, matrix=pymupdf.Matrix(width / clip.width, width / clip.width), alpha=False)
    save_webp(Image.frombytes("RGB", (pix.width, pix.height), pix.samples), dest)


def save_webp(im: Image.Image, dest: Path, max_width: int = 1400) -> None:
    im = im.convert("RGB")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
    im.save(dest, "WEBP", quality=60, method=4)


def parse_group(head: Line, lines: list[Line], ctx: dict) -> dict:
    a, b = HEADER.match(head.text).groups()
    a, b = int(a), int(b or a)
    title = re.sub(rf"\s*{DASH}\s*", "–", head.text)
    if (ctx["id"], a, b) in RANGE_FIX:
        a, b = RANGE_FIX[ctx["id"], a, b]
        title = f"Questions {a}–{b}"
    nums = list(range(a, b + 1))
    g = {"title": title, "nums": nums}
    # leading italic lines are the instructions
    k = 0
    while k < len(lines) and lines[k].all("i") and lines[k].size < 13:
        k += 1
    instr, body = lines[:k], lines[k:]
    # a few files set some of the instructions in regular type
    while k < len(lines) and re.match(r"(Choose|Complete|Write|Label|Do the|In boxes|Which (para|sect)|Match|Look at|NB\b"
                                      r"|Reading Passage|(YES|NO|TRUE|FALSE|NOT GIVEN) *if )", lines[k].text):
        k += 1
    while k < len(lines) and lines[k].all("i") and lines[k].size < 13:
        k += 1
    instr, body = lines[:k], lines[k:]
    plain = " ".join(l.text for l in instr)
    low = plain.lower()
    g["instr"] = []
    prev = None
    for l in instr:
        h = rich(l.spans, True, False)
        key = re.match(r"^(TRUE|FALSE|YES|NO|NOT GIVEN)\b\s*(.+)$", l.text)
        if key and "agree" in low and not re.match(r"^NO MORE", l.text):
            g["instr"].append(f"<b class=key>{key.group(1)}</b> {html.escape(key.group(2))}")
        elif prev is not None and l.page == prev.page and l.y - prev.y < 20 and not g["instr"][-1].startswith("<b class=key"):
            g["instr"][-1] = join([g["instr"][-1], h])
        else:
            g["instr"].append(h)
        prev = l
    npat = "|".join(str(n) for n in sorted(nums, reverse=True))

    # option box: a list of letters or roman numerals which follows (or precedes) the questions
    def pull_list(body, roman):
        pat = "|".join(sorted(ROMAN, key=len, reverse=True)) if roman else "[A-N]"
        first = "i" if roman else "A"
        idx = [n for n, l in enumerate(body) if (f := split_options(l, pat)) and f[0][0] == first and not GAP.search(l.text)]
        if not idx:
            return body, None
        s = idx[-1]
        e = s
        while e < len(body) and not (e > s and (lead(body[e], npat))):
            e += 1
        t = s
        while t > 0 and body[t - 1].all("b") and not lead(body[t - 1], npat) and body[t].page == body[t - 1].page \
                and not GAP.search(body[t - 1].text):
            t -= 1
        title, opts = parse_list(body[t:e], roman)
        return body[:t] + body[e:], {"t": title, "o": opts}

    if re.search(r"complete the (table|diagram|flow)|label the", low):
        used = [l for l in body]
        listing = None
        if re.search(rf"list of words|[A-Z]{DASH}[A-Z],", plain):
            body, listing = pull_list(body, False)
        top = instr[-1].y + 8
        g["type"] = "crop"
        page = instr[-1].page
        end = ctx["end"](page, head)
        name = f"{ctx['id']}-q{nums[0]}.webp"
        last = [l for l in used if l.page == page]
        bottom = min(end, max([l.y + 12 for l in last] + [i["bbox"][3] + 8 for i in ctx["doc"][page].get_image_info() if i["bbox"][3] < end + 5]
                              + [d["rect"].y1 + 6 for d in ctx["doc"][page].get_drawings() if d["rect"].y1 < end + 5]))
        crop(ctx["doc"], page, top, bottom, ctx["img"] / name)
        g["img"] = [name]
        extra = sorted({l.page for l in used if l.page != page})
        for pg in extra:
            ys = [l.y for l in used if l.page == pg]
            nm = f"{ctx['id']}-q{nums[0]}-{pg}.webp"
            crop(ctx["doc"], pg, min(ys) - 24, max(ys) + 16, ctx["img"] / nm)
            g["img"].append(nm)
        if listing:
            g["list"] = listing
        return g

    multi = re.search(r"choose (two|three|four|five) (?:correct )?(?:letters|answers)", low)
    if multi:
        g["type"] = "multi"
        size = {"two": 2, "three": 3, "four": 4, "five": 5}[multi.group(1)]
        g["parts"] = []
        stem, opts = [], []

        def flush():
            if opts:
                base = len(g["parts"]) * size
                g["parts"].append({"nums": nums[base:base + size], "h": re.sub(r"^\d+( and |[-–])\d+\s*", "", join(stem)),
                                   "o": [[x, join(y)] for x, y in opts]})
        for l in body:
            m = lead(l, "[A-H]")
            if m and m[0] == next_label(opts, False):
                opts.append([m[0], [rich(m[1])]])
            elif opts and (re.match(r"^(\d|Which)", l.text)):
                flush()
                stem, opts = [rich(l.spans)], []
            elif opts:
                opts[-1][1].append(rich(l.spans))
            else:
                stem.append(rich(l.spans))
        flush()
        return g

    gaps = {int(n) for n in GAP.findall(" ".join(l.text for l in body))} & set(nums)
    fill = re.search(r"complete (the|each)|words? (only|and)|more than", low)
    if len(gaps) >= max(1, len(nums) - 1) and fill:
        g["type"] = "gap"
        if re.search(r"list of|word list|below|from the box", low) and not re.search(r"from (the )?(passage|text)", low):
            body, listing = pull_list(body, False)
            if listing:
                g["list"] = listing
                g["choices"] = [o[0] for o in listing["o"]]
        g["blocks"] = gap_blocks(body, nums)
        return g

    # numbered items
    g["type"] = "items"
    if "true" in low and "false" in low:
        g["choices"] = ["TRUE", "FALSE", "NOT GIVEN"]
    elif re.search(r"\byes\b", low) and "not given" in low:
        g["choices"] = ["YES", "NO", "NOT GIVEN"]
    mcq = "correct letter, a, b, c" in low and not re.search(r"match|look at|which (paragraph|section)|complete", low)
    if "heading" in low:
        body, listing = pull_list(body, True)
    elif not mcq and "choices" not in g:
        body, listing = pull_list(body, False)
    else:
        listing = None
    if listing:
        g["list"] = listing
        g["choices"] = [o[0] for o in listing["o"]]
    elif "choices" not in g and not mcq:
        m = re.search(rf"\b([A-Z]){DASH}([A-Z])\b", plain)
        if m and re.search(r"paragraph|section", low):
            g["choices"] = [chr(c) for c in range(ord(m.group(1)), ord(m.group(2)) + 1)]
    if "choices" not in g and "classify" in low:
        opts = [f[0] for l in instr if (f := split_options(l, "[A-H]"))]
        g["choices"] = [o[0] for o in opts]
    items, before = [], []
    for l in body:
        m = lead(l, npat)
        if len(nums) == 1 and not items and not m:
            m = (str(nums[0]), l.spans)  # a single question printed without its number
        if m and int(m[0]) == nums[0] + len(items):
            items.append({"n": int(m[0]), "p": [rich(m[1])], "o": []})
            continue
        o = lead(l, "[A-H]") if mcq and items else None
        if o and o[0] == next_label(items[-1]["o"], False):
            items[-1]["o"].append([o[0], [rich(o[1])]])
        elif not items:
            before.append(rich(l.spans))
        elif items[-1]["o"]:
            items[-1]["o"][-1][1].append(rich(l.spans))
        else:
            items[-1]["p"].append(rich(l.spans))
    if fill and items and all(BLANK.search(" ".join(it["p"])) for it in items):
        # sentence completion: the number is in the margin and the blank inside the sentence
        g["type"] = "gap"
        g["blocks"] = [{"k": "p", "h": BLANK.sub(f"{{{{{it['n']}}}}}", join(it["p"]), count=1)} for it in items]
        return g
    if before:
        g["before"] = before
    g["items"] = []
    for it in items:
        q = {"n": it["n"], "h": re.sub(r"[_＿]{3,}|[.…]{4,}", "", join(it["p"])).strip()}
        if it["o"]:
            q["o"] = [[x, join(y)] for x, y in it["o"]]
        g["items"].append(q)
    if not mcq and "choices" not in g:
        g["text"] = True
    return g


# ---------------------------------------------------------------- whole PDF
def parse_pdf(path: Path, tid: str, img_dir: Path) -> dict:
    doc = pymupdf.open(path)
    lines: list[Line] = []
    for n, page in enumerate(doc):
        ls = page_lines(page, n)
        body = []
        for l in ls:
            if l.text.startswith("Disclaimer") or re.match(r"^KEY\b", l.text):
                break
            body.append(l)
        body = [l for l in body if not re.search(r"[\u4e00-\u9fff\u2f00-\u2fdf]", l.text)]
        if n < 2 or not page.get_images() or len(body) >= 3:  # otherwise an answer page
            lines += body
    # split into: intro / question groups / passage
    lines = [l for l in lines if l.text]
    segs, k = [], 0
    while k < len(lines) and (re.match(r"^(R\s*E\s*A\s*D\s*I\s*N\s*G\s+P|You should spend|Passage \d|on the following)", l0 := lines[k].text) or
                              (k and lines[k].y - lines[k - 1].y < 20 and lines[k].all("i") and not HEADER.match(l0))):
        k += 1
    for l in lines[k:]:
        if HEADER.match(l.text):
            segs.append(["q", l, []])
        elif l.size > 13 and l.all("b") and segs and all(s[0] == "q" for s in segs) and l.page != segs[-1][1].page \
                and "heading" in " ".join(x.text for x in segs[-1][2]).lower():
            segs.append(["p", None, [l]])
        elif not segs:
            segs.append(["p", None, [l]])
        else:
            segs[-1][2].append(l)

    def end_of(page, head):
        ys = [s[1].y for s in segs if s[0] == "q" and s[1].page == page and s[1].y > head.y]
        for r in doc[page].search_for("Disclaimer"):
            ys.append(r.y0)
        return min(ys, default=doc[page].rect.height - 20) - 14

    ctx = {"doc": doc, "id": tid, "img": img_dir, "end": end_of}
    plines = [l for s in segs if s[0] == "p" for l in s[2]]
    title, sub, paras = parse_passage(plines)
    figures = []
    for n in sorted({l.page for l in plines}):
        for info in doc[n].get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            if x1 - x0 > 60:
                name = f"{tid}-fig{len(figures)}.webp"
                crop(doc, n, y0, y1, img_dir / name, x0, x1, 800)
                figures.append(name)
    groups = [parse_group(s[1], s[2], ctx) for s in segs if s[0] == "q"]
    return dict(title=title, sub=sub, passage=paras, figures=figures, groups=groups)


def catalogue() -> list[dict]:
    res = []
    topics = json.loads(TOPICS.read_text("utf-8"))
    base = next(ROOT.glob("ZYZ*"))
    for path in sorted(base.rglob("*.pdf")):
        rel = path.relative_to(base).as_posix()
        if "】/" in rel or "非原文" in rel or "仅原文无题" in rel:
            continue  # generated copy, background reading, passage without questions
        m = re.match(r"^(?:(\d+)\. )?P(\d)(?:\([^)]*\))? - (.+?)(?:【.】)?\.pdf$", path.name)
        num, part, name = m.groups()
        z = re.search(r"\s+([A-Z]{2}(?=[\u4e00-\u9fff]))?[\u4e00-\u9fff].*$", name)
        en = (name[: z.start()] if z else name).replace("_", "?").strip()
        en = re.sub(r"(?<=[a-z])\d$", "", en)  # stray digit: "The Placebo Effect5"
        tid = f"p{part}-{num or 'drama'}"
        res.append(dict(id=tid, part=int(part), freq="cao" if "/1. 高频/" in rel else "vua",
                        title=en, topic=topics.get(tid, ""), path=path))
    res.sort(key=lambda t: (t["part"], t["freq"] != "cao", int(re.sub(r"\D", "", t["id"][3:]) or 999)))
    return res


def check(t: dict) -> list[str]:
    errs = []
    want = {1: range(1, 14), 2: range(14, 27), 3: range(27, 41)}[t["part"]]
    nums = [n for g in t["groups"] for n in g["nums"]]
    if nums != list(want):
        errs.append(f"numbers {nums}")
    if len(t["passage"]) < 4:
        errs.append(f"passage has {len(t['passage'])} paragraphs")
    for g in t["groups"]:
        w = f"Q{g['nums'][0]}"
        if g["type"] == "gap":
            got = [int(n) for b in g["blocks"] for n in re.findall(r"\{\{(\d+)\}\}", b["h"])]
            if sorted(got) != g["nums"]:
                errs.append(f"{w} gaps {got}")
            if "choices" not in g and not re.search(r"passage|text|word", " ".join(g["instr"]), re.I):
                errs.append(f"{w} gap without word list")
        elif g["type"] == "items":
            if [i["n"] for i in g["items"]] != g["nums"]:
                errs.append(f"{w} items {[i['n'] for i in g['items']]}")
            if any(not i["h"] for i in g["items"]):
                errs.append(f"{w} empty stem")
            if not g.get("choices") and not g.get("text") and any(len(i.get("o", [])) < 3 for i in g["items"]):
                errs.append(f"{w} mcq options {[len(i.get('o', [])) for i in g['items']]}")
            if g.get("text") and "answer the q" not in " ".join(g["instr"]).lower():
                errs.append(f"{w} fell back to text input: {g['instr'][:2]}")
        elif g["type"] == "multi":
            if [n for p in g["parts"] for n in p["nums"]] != g["nums"] or any(len(p["o"]) < 5 for p in g["parts"]):
                errs.append(f"{w} multi {[(p['nums'], len(p['o'])) for p in g['parts']]}")
        if "list" in g:
            labs = [o[0] for o in g["list"]["o"]]
            seq = ROMAN if labs and labs[0] == "i" else [chr(65 + n) for n in range(20)]
            if labs != seq[: len(labs)] or any(not o[1] for o in g["list"]["o"]):
                errs.append(f"{w} list {labs}")
    return errs


def check_explanations(t: dict) -> list[str]:
    """Every question is explained once, and every quote is really in the passage."""
    errs = []
    want = sorted(n for g in t["groups"] for n in g["nums"])
    got = sorted(n for e in t["expl"] for n in e["n"])
    if got != want:
        errs.append(f"explanations for {got}")
    squash = lambda h: re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", h)))
    passage = "".join(squash(p["h"]) for p in t["passage"])
    for e in t["expl"]:
        errs += [f"Q{e['n'][0]} quote not in passage: {q[:40]}" for q in e["q"] if squash(q) not in passage]
    if re.search(r"[\u3400-\u9fff]", json.dumps(t, ensure_ascii=False)):
        errs.append("Chinese text left")
    return errs


def build_one(t: dict, answers: dict, expl: list[dict]) -> list[str]:
    data = {k: v for k, v in t.items() if k != "path"}
    data |= {k: v for k, v in parse_pdf(t["path"], t["id"], OUT / "img").items() if k != "title"}
    data["answers"] = answers
    data["expl"] = expl
    errs = check(data) + check_explanations(data)
    for g in data["groups"]:
        for n in g["nums"]:
            opts = g.get("choices")
            if g["type"] == "multi":
                opts = [o[0] for p in g["parts"] if n in p["nums"] for o in p["o"]]
            elif g["type"] == "items" and not opts and not g.get("text"):
                opts = [o[0] for i in g["items"] if i["n"] == n for o in i["o"]]
            if opts and str(n) in answers and answers[str(n)][0] not in opts:
                errs.append(f"Q{n} answer {answers[str(n)]} is not an option")
    missing = [n for g in data["groups"] for n in g["nums"] if str(n) not in answers]
    if missing:
        errs.append(f"no answer for {missing}")
    (OUT / "data" / f"{t['id']}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), "utf-8")
    return errs


def main() -> int:
    answers = json.loads(ANSWERS.read_text("utf-8")) if ANSWERS.exists() else {}
    explanations = json.loads(EXPLANATIONS.read_text("utf-8"))
    only = set(sys.argv[1:])
    if not only and OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "img").mkdir(exist_ok=True)
    tests, bad = catalogue(), 0
    todo = [t for t in tests if not only or t["id"] in only]
    with ProcessPoolExecutor() as pool:
        for t, errs in zip(todo, pool.map(build_one, todo, [answers.get(t["id"], {}) for t in todo],
                                          [explanations.get(t["id"], []) for t in todo])):
            if errs:
                bad += 1
                print(t["id"], t["title"][:40], "|", "; ".join(errs))
    listing = [{k: v for k, v in t.items() if k != "path"} for t in tests]
    (OUT / "list.json").write_text(json.dumps(listing, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(f"{len(listing)} tests, {bad} with warnings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
