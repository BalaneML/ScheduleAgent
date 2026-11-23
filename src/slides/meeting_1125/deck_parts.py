"""
deck_parts.py
=============
進捗報告のスライド（all-meeting.pptx）を python-pptx で組むための部品。

書式は 2026-11-18 の分（DomainTransfer_trial の src/models/Stage2_Common/slides/meeting_1118/）に合わせる。
set_font・new_slide・add_table・add_text・add_note は同じフォルダの build_deck.py から、
add_box・add_arrow・add_label・move_after は update_deck.py から写し、次を足した。

    - copy_slide_number・set_slide_number_text: ページ番号の枠を下書きから写す
      （python-pptx の add_slide はページ番号の枠を写さないため）
    - remove_body_placeholder・fill_body_placeholder: 下書きの本文の枠を消す・書き換える
    - add_rect・add_line: 枠線なしの四角と、矢じりなしの線
    - add_day_chart: 1 人の 1 日を、活動ごとの行に帯で描く
    - set_notes: ノート（数値の出どころ）を書く

書式の決まり（スライド書式ルール）:
    - 文字は Meiryo UI。本文の文字は黒で、グレーは罫線にだけ使う
    - 表は Medium Style 2 – Accent 1、18pt（列や行が多い表だけ小さくする）
    - 本文は「・」付き 20pt、注記は 14pt。注記は右下のページ番号の枠（x = 9.88 inch から）に重ねない
"""
from __future__ import annotations

import copy
from collections.abc import Sequence

from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.presentation import Presentation
from pptx.shapes.autoshape import Shape
from pptx.slide import Slide
from pptx.util import Inches, Pt

FONT = "Meiryo UI"
BLACK = RGBColor(0x00, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NAVY = RGBColor(0x1F, 0x4E, 0x79)
RED = RGBColor(0xC0, 0x00, 0x00)
GRID = RGBColor(0xBF, 0xBF, 0xBF)          # 罫線だけに使うグレー
FILL_DATA = RGBColor(0xDE, 0xEB, 0xF7)     # データ・集計表
FILL_LLM = RGBColor(0xFB, 0xE5, 0xD6)      # LLM が書く段
FILL_CODE = RGBColor(0xE2, 0xF0, 0xD9)     # コードが計算する段
TABLE_STYLE_ID = "{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"  # Medium Style 2 – Accent 1（これまでの表と同じ）

NOTE_LEFT, NOTE_WIDTH = 0.6, 9.1           # 注記の左端と幅（inch）。ページ番号の枠の手前で止める

# 社会生活基本調査の 20 分類（調査票 A の番号順。0 始まりの番号 = 活動コード − 1）
ACT20_JA: list[str] = [
    "睡眠", "身の回りの用事", "食事", "通勤・通学", "仕事", "学業", "家事", "介護・看護", "育児", "買い物",
    "移動（通勤・通学を除く）", "テレビ・ラジオ・新聞・雑誌", "休養・くつろぎ", "学習・自己啓発・訓練（学業以外）",
    "趣味・娯楽", "スポーツ", "ボランティア活動・社会参加活動", "交際・付き合い", "受診・療養", "その他",
]

# 帯の図の色（20 分類）。睡眠・仕事・家事・食事・通勤は 11/18 の SA の図と同じ色
ACT20_COLOR: list[RGBColor] = [
    RGBColor(0x1F, 0x4E, 0x79), RGBColor(0x9D, 0xC3, 0xE6), RGBColor(0xFF, 0xC0, 0x00), RGBColor(0x5B, 0x9B, 0xD5),
    RGBColor(0xED, 0x7D, 0x31), RGBColor(0xC0, 0x00, 0x00), RGBColor(0x70, 0xAD, 0x47), RGBColor(0x84, 0x3C, 0x0C),
    RGBColor(0xFF, 0x66, 0x99), RGBColor(0xBF, 0x90, 0x00), RGBColor(0x2E, 0x75, 0xB6), RGBColor(0x70, 0x30, 0xA0),
    RGBColor(0x38, 0x57, 0x23), RGBColor(0x00, 0x99, 0x99), RGBColor(0xCC, 0x66, 0x00), RGBColor(0x00, 0xB0, 0x50),
    RGBColor(0x99, 0x66, 0x33), RGBColor(0xFF, 0x99, 0x66), RGBColor(0x66, 0x33, 0x99), RGBColor(0x80, 0x80, 0x00),
]


# ---------------------------------------------------------------- 文字の書式

def set_font(run_font, size: float, bold: bool = False, color: RGBColor = BLACK) -> None:
    """文字に Meiryo UI（欧文・和文とも）・色・大きさを付ける。

    Args:
        run_font: python-pptx の Font（run.font）。
        size: pt。
        bold: 太字にするか。
        color: 文字の色。
    """
    run_font.name = FONT
    run_font.size = Pt(size)
    run_font.bold = bold
    run_font.color.rgb = color
    r_pr = run_font._rPr
    ea = r_pr.find(qn("a:ea"))
    if ea is None:
        ea = OxmlElement("a:ea")
        r_pr.append(ea)          # a:latin の後ろに置く（name を先に入れているので順番は保たれる）
    ea.set("typeface", FONT)


def normalize_title(text: str) -> str:
    """見出しの改行（\\x0b）と前後の空白を除く。下書きの表紙は「進捗報告\\x0b2026-11-25」になっている。"""
    return text.replace("\x0b", "").replace("\n", "").strip()


# ---------------------------------------------------------------- スライドの出し入れ

def slide_title(slide: Slide) -> str:
    """スライドの見出し（改行を除く）。見出しの枠が無ければ空文字。"""
    title = slide.shapes.title
    return normalize_title(title.text_frame.text) if title is not None else ""


def new_slide(prs: Presentation, title: str) -> Slide:
    """Title and Content のスライドを末尾に足し、見出しを入れる（本文の枠は消す）。

    見出しの大きさはマスターから継承する（これまでのスライドと同じ）。
    ページ番号の枠は付かないので、copy_slide_number で下書きから写す。

    Args:
        prs: Presentation。
        title: 見出し。サブタイトルは付けない。

    Returns:
        足したスライド。
    """
    layout = next(lo for lo in prs.slide_layouts if lo.name == "Title and Content")
    slide = prs.slides.add_slide(layout)
    set_title(slide, title)
    remove_body_placeholder(slide)
    return slide


def set_title(slide: Slide, title: str) -> None:
    """見出しの文字を置き換える（大きさ・太字はマスターから継承する）。"""
    shape = slide.shapes.title
    if shape is None:
        raise RuntimeError("見出しの枠が無いスライド")
    shape.text_frame.text = title


def remove_body_placeholder(slide: Slide) -> None:
    """本文の枠（idx = 1）を消す。表・図・テキストボックスを自分で置くスライドで使う。"""
    for ph in list(slide.placeholders):
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)


def fill_body_placeholder(slide: Slide, items: Sequence[tuple[str, int]]) -> None:
    """本文の枠（idx = 1）の文字を書き換える。大きさと行頭の記号はマスターから継承する。

    Args:
        slide: 下書きのスライド。
        items: 各行の (文字, 段)。段は 0 始まり。

    Raises:
        RuntimeError: 本文の枠が無いとき。
    """
    body = next((ph for ph in slide.placeholders if ph.placeholder_format.idx == 1), None)
    if not isinstance(body, Shape):
        raise RuntimeError("本文の枠が無いスライド")
    tf = body.text_frame
    tf.clear()   # 1 段落目だけを残し、その中の文字を消す
    for k, (text, level) in enumerate(items):
        para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        para.level = level
        para.add_run().text = text


def _slide_number_sp(slide: Slide):
    """スライドのページ番号の枠（p:sp）を返す。無ければ None。"""
    for sp in slide.shapes._spTree.iterchildren(qn("p:sp")):
        ph = sp.find(".//" + qn("p:ph"))
        if ph is not None and ph.get("type") == "sldNum":
            return sp
    return None


def copy_slide_number(src: Slide, dst: Slide) -> None:
    """src のページ番号の枠を dst に写す。番号はフィールド（slidenum）なので、表示は位置に合わせて変わる。

    Args:
        src: ページ番号の枠を持つ下書きのスライド。
        dst: 写し先（new_slide で足したスライド）。

    Raises:
        RuntimeError: src にページ番号の枠が無いとき。
    """
    sp = _slide_number_sp(src)
    if sp is None:
        raise RuntimeError("写し元にページ番号の枠が無い")
    new_sp = copy.deepcopy(sp)
    used = [int(el.get("id")) for el in dst.shapes._spTree.iter(qn("p:cNvPr"))]
    new_sp.find(".//" + qn("p:cNvPr")).set("id", str(max(used) + 1))
    dst.shapes._spTree.append(new_sp)


def set_slide_number_text(slide: Slide, number: int) -> None:
    """ページ番号のフィールドに入っている表示用の文字を number にする（PowerPoint は開くときに数え直す）。"""
    sp = _slide_number_sp(slide)
    if sp is None:
        return
    for fld in sp.iter(qn("a:fld")):
        if fld.get("type") == "slidenum":
            t = fld.find(qn("a:t"))
            if t is not None:
                t.text = str(number)


def slide_rid(prs: Presentation, slide: Slide) -> str:
    """スライドの関係 ID（presentation.xml の sldId の r:id）。"""
    for rel in prs.part.rels.values():
        if rel.reltype.endswith("/slide") and rel.target_part is slide.part:
            return rel.rId
    raise RuntimeError("スライドの関係 ID が見つからない")


def move_after(prs: Presentation, slides: Sequence[Slide], anchor: Slide) -> None:
    """slides（末尾に足したもの）を、この順で anchor の直後へ移す。"""
    id_lst = prs.slides._sldIdLst
    ids = list(id_lst)
    anchor_el = next(el for el in ids if el.get(qn("r:id")) == slide_rid(prs, anchor))
    pos = ids.index(anchor_el)
    for k, sl in enumerate(slides):
        el = next(e for e in id_lst if e.get(qn("r:id")) == slide_rid(prs, sl))
        id_lst.remove(el)
        id_lst.insert(pos + 1 + k, el)


def set_notes(slide: Slide, text: str) -> None:
    """ノートに text を書く（数値の出どころ・補足）。"""
    frame = slide.notes_slide.notes_text_frame
    if frame is None:
        raise RuntimeError("ノートの本文の枠が無い")
    frame.text = text


# ---------------------------------------------------------------- 表と文字

def add_table(slide: Slide, rows: Sequence[Sequence[str]], left: float, top: float,
              col_widths: Sequence[float], size: float = 18, row_h: float = 0.45,
              center: bool = True) -> None:
    """ネイティブの表を置く。1 行目は見出し。セル全体が `**…**` なら太字にする。セルの中の改行は段落にする。

    Args:
        slide: 置くスライド。
        rows: 見出しを含む表の文字。
        left: 左端（inch）。
        top: 上端（inch）。
        col_widths: 列の幅（inch）。
        size: 文字の大きさ（pt）。
        row_h: 行の高さ（inch）。文字が折り返すと PowerPoint が行を広げる。
        center: 2 列目より右を中央にそろえるか（False なら全列を左にそろえる）。
    """
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top),
                                   Inches(sum(col_widths)), Inches(row_h * n_rows))
    tbl_pr = shape._element.graphic.graphicData.tbl.tblPr
    style = tbl_pr.find(qn("a:tableStyleId"))
    if style is None:
        style = OxmlElement("a:tableStyleId")
        tbl_pr.append(style)
    style.text = TABLE_STYLE_ID
    table = shape.table
    for j, w in enumerate(col_widths):
        table.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        table.rows[i].height = Inches(row_h)
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            bold = text.startswith("**") and text.endswith("**")
            for k, line in enumerate((text.strip("*") if bold else text).split("\n")):
                para = cell.text_frame.paragraphs[0] if k == 0 else cell.text_frame.add_paragraph()
                para.alignment = PP_ALIGN.CENTER if (center and j > 0) else PP_ALIGN.LEFT
                run = para.add_run()
                run.text = line
                set_font(run.font, size, bold=bold or i == 0, color=WHITE if i == 0 else BLACK)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE


def add_text(slide: Slide, lines: Sequence[str | tuple[str, int]], left: float, top: float,
             width: float, height: float, size: float = 20, bullet: bool = True,
             space_after: float = 6) -> None:
    """テキストの箱を置く。要素が (文字, 段) なら段で字下げする。`**…**` の部分は太字にする。

    Args:
        slide: 置くスライド。
        lines: 各行の文字、または (文字, 段 0/1)。
        left: 左端（inch）。
        top: 上端（inch）。
        width: 幅（inch）。
        height: 高さ（inch）。
        size: 段 0 の大きさ（pt）。段 1 は 2pt 小さくする。
        bullet: 行頭に「・」（段 1 は「–」）を付けるか。
        space_after: 段落の後の空き（pt）。
    """
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for k, item in enumerate(lines):
        text, level = (item, 0) if isinstance(item, str) else item
        para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        para.space_after = Pt(space_after)
        mark = ("・" if level == 0 else "　– ") if bullet else ""
        parts = text.split("**")
        for idx, part in enumerate([mark] + parts):
            if not part:
                continue
            run = para.add_run()
            run.text = part
            is_bold = idx > 0 and (idx - 1) % 2 == 1
            set_font(run.font, size - 2 * level, bold=is_bold)


def add_note(slide: Slide, lines: str | Sequence[str], top: float = 6.85) -> None:
    """下端の注記（14pt）。ページ番号の枠に重ならない幅にする。

    Args:
        slide: 置くスライド。
        lines: 注記（1 行なら文字、複数行なら行の並び）。
        top: 上端（inch）。
    """
    items = [lines] if isinstance(lines, str) else list(lines)
    add_text(slide, items, NOTE_LEFT, top, NOTE_WIDTH, 0.3 * len(items) + 0.1, size=14, bullet=False,
             space_after=0)


# ---------------------------------------------------------------- 図の部品

def add_box(slide: Slide, left: float, top: float, width: float, height: float,
            lines: Sequence[tuple[str, float, bool]], fill: RGBColor,
            text_color: RGBColor = BLACK, border: bool = True,
            shape_type: MSO_SHAPE = MSO_SHAPE.ROUNDED_RECTANGLE) -> None:
    """文字入りの図形を置く。

    Args:
        slide: 置くスライド。
        left, top, width, height: 位置と大きさ（inch）。
        lines: 各行の (文字, pt, 太字)。
        fill: 塗りの色。
        text_color: 文字の色。
        border: 黒の枠線を付けるか。
        shape_type: 図形の種類。
    """
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if border:
        shape.line.color.rgb = BLACK
        shape.line.width = Pt(1.25)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for k, (text, size, bold) in enumerate(lines):
        para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.CENTER
        run = para.add_run()
        run.text = text
        set_font(run.font, size, bold=bold, color=text_color)


def add_rect(slide: Slide, left: float, top: float, width: float, height: float, fill: RGBColor) -> None:
    """枠線も影も無い塗りの四角（帯の図のバー）。"""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False


def add_line(slide: Slide, x1: float, y1: float, x2: float, y2: float,
             color: RGBColor = GRID, width: float = 0.75, dashed: bool = False) -> None:
    """矢じりの無い線（目盛り・軸・区切り）。"""
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    if dashed:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH


def add_arrow(slide: Slide, x1: float, y1: float, x2: float, y2: float,
              dashed: bool = False, color: RGBColor = BLACK, width: float = 2.0) -> None:
    """(x1, y1) から (x2, y2) への矢印（inch）。

    Args:
        slide: 置くスライド。
        x1, y1: 始点。
        x2, y2: 終点（矢じりの側）。
        dashed: 破線にするか。
        color: 線の色。
        width: 線の太さ（pt）。
    """
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    if dashed:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = conn.line._get_or_add_ln()
    tail = OxmlElement("a:tailEnd")
    ln.append(tail)              # a:ln の子の最後（塗り・破線の後ろ）に置く
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")


def add_label(slide: Slide, text: str, left: float, top: float, width: float, height: float,
              size: float = 18, bold: bool = False, align: PP_ALIGN = PP_ALIGN.LEFT,
              color: RGBColor = BLACK) -> None:
    """枠の無い文字を置く。text の改行（\\n）で段落を分ける。"""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    for k, line in enumerate(text.split("\n")):
        para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        para.alignment = align
        run = para.add_run()
        run.text = line
        set_font(run.font, size, bold=bold, color=color)


def add_day_chart(slide: Slide, slots: Sequence[int], left: float, top: float, label_w: float,
                  plot_w: float, row_h: float = 0.42, bar_h: float = 0.30, size: float = 16) -> float:
    """1 人の 1 日（96 スロット、04:00 起点）を、活動ごとの行に帯で描く。

    行は 1 日に出てくる活動だけを調査票 A の番号順に並べる。凡例は置かず、行の左に活動名を書く。
    目盛りは 4 時間ごと（縦の薄い線と時刻）。

    Args:
        slide: 置くスライド。
        slots: 96 個の活動の番号（0 始まり、20 分類）。
        left: 活動名の列の左端（inch）。
        top: 1 行目の上端（inch）。
        label_w: 活動名の列の幅（inch）。
        plot_w: 帯を描く部分の幅（inch）。
        row_h: 行の高さ（inch）。
        bar_h: 帯の高さ（inch）。
        size: 活動名と時刻の文字の大きさ（pt）。

    Returns:
        時刻の文字の下端（inch）。図の下に文字を置くときの目安。
    """
    n_slots = len(slots)
    acts = sorted(set(slots))
    x0 = left + label_w
    slot_w = plot_w / n_slots
    bottom = top + row_h * len(acts)

    # 目盛り（4 時間 = 16 スロットごと）。帯より先に描いて、帯の下に敷く
    for s in range(0, n_slots + 1, 16):
        x = x0 + s * slot_w
        add_line(slide, x, top, x, bottom)
        hour = (4 + s // 4) % 24
        add_label(slide, f"{hour}:00", x - 0.45, bottom + 0.04, 0.9, 0.35, size=size - 2, align=PP_ALIGN.CENTER)
    add_line(slide, x0, bottom, x0 + plot_w, bottom, color=BLACK, width=1.0)

    for r, act in enumerate(acts):
        y = top + r * row_h
        add_label(slide, ACT20_JA[act], left, y + (row_h - 0.36) / 2, label_w - 0.1, 0.36, size=size,
                  align=PP_ALIGN.RIGHT)
        # 同じ活動が続くスロットを 1 本の帯にまとめる
        s = 0
        while s < n_slots:
            if slots[s] != act:
                s += 1
                continue
            e = s
            while e < n_slots and slots[e] == act:
                e += 1
            add_rect(slide, x0 + s * slot_w, y + (row_h - bar_h) / 2, (e - s) * slot_w, bar_h, ACT20_COLOR[act])
            s = e
    return bottom + 0.4
