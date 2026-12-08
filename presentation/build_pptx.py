"""Build a minimalist Stanford-lecture-style 16:9 PowerPoint deck (.pptx) on pure white canvas."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "presentation" / "figures"
OUT_PPTX = ROOT / "presentation" / "Factor_Feedback_Lab_v3_Pre.pptx"

EMU_PER_INCH = 914400
SLIDE_W = int(13.333333 * EMU_PER_INCH)  # 12192000 (16:9)
SLIDE_H = int(7.5 * EMU_PER_INCH)        # 6858000

# Stanford Lecture Minimalist Palette (Pure White + Cardinal + Charcoal)
C_WHITE = "FFFFFF"
C_CARDINAL = "8C1515"   # Stanford Cardinal accent
C_CHARCOAL = "1F2933"   # Primary dark ink
C_BODY = "334155"       # Body text
C_MUTED = "64748B"      # Subtle captions / footer
C_RULE = "D9E2EC"       # Thin hairline divider
C_TINT = "F8FAFC"       # Ultra-light tint for subtle formula/callout strip only
C_TEAL = "0E7C7B"       # Matches chart primary highlight

FONT_MAIN = "PingFang SC"


def emu(inches: float) -> int:
    return int(round(inches * EMU_PER_INCH))


def xml_esc(text: str) -> str:
    return escape(text, {'"': "&quot;", "'": "&apos;"})


@dataclass
class Paragraph:
    text: str
    size: float = 15.0
    bold: bool = False
    color: str = C_BODY
    align: str = "l"  # l, ctr, r
    space_before: float = 0.0
    space_after: float = 8.0
    bullet: bool = False
    runs: Optional[List[Tuple[str, bool, Optional[str], Optional[float]]]] = None


@dataclass
class SlideBuilder:
    index: int
    total_slides: int = 18
    notes: str = ""
    shapes: List[str] = field(default_factory=list)
    images: List[Tuple[str, Path]] = field(default_factory=list)
    _next_id: int = 2
    _char_count: int = 0

    def _id(self) -> int:
        val = self._next_id
        self._next_id += 1
        return val

    def add_line_rect(self, x: float, y: float, w: float, h: float, fill: str = C_RULE):
        sid = self._id()
        self.shapes.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Rule{sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            f'<a:ln><a:noFill/></a:ln>'
            f'</p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="zh-CN"/></a:p></p:txBody>'
            f'</p:sp>'
        )

    def add_textbox(
        self, x: float, y: float, w: float, h: float,
        paragraphs: List[Paragraph],
        fill: Optional[str] = None,
        pad_lr: float = 0.04, pad_tb: float = 0.02, valign: str = "t",
        count_text: bool = True,
    ):
        sid = self._id()
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        p_xml_list = []
        for p in paragraphs:
            spc_bef = f'<a:spcBef><a:spcPts val="{int(p.space_before * 100)}"/></a:spcBef>' if p.space_before else ""
            spc_aft = f'<a:spcAft><a:spcPts val="{int(p.space_after * 100)}"/></a:spcAft>' if p.space_after else ""
            mar = ' marL="220000" indent="-170000"' if p.bullet else ""
            bu = f'<a:buClr><a:srgbClr val="{C_CARDINAL}"/></a:buClr><a:buChar char="•"/>' if p.bullet else "<a:buNone/>"
            ppr = f'<a:pPr algn="{p.align}"{mar}>{spc_bef}{spc_aft}{bu}</a:pPr>'

            if p.runs:
                r_parts = []
                for r_text, r_bold, r_col, r_sz in p.runs:
                    if count_text:
                        self._char_count += len(r_text.strip())
                    sz = int((r_sz if r_sz is not None else p.size) * 100)
                    col = r_col or p.color
                    b_attr = ' b="1"' if r_bold else ""
                    r_parts.append(
                        f'<a:r><a:rPr lang="zh-CN" sz="{sz}"{b_attr} dirty="0">'
                        f'<a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
                        f'<a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/>'
                        f'</a:rPr><a:t>{xml_esc(r_text)}</a:t></a:r>'
                    )
                runs_xml = "".join(r_parts)
            else:
                if count_text:
                    self._char_count += len(p.text.strip())
                sz = int(p.size * 100)
                b_attr = ' b="1"' if p.bold else ""
                runs_xml = (
                    f'<a:r><a:rPr lang="zh-CN" sz="{sz}"{b_attr} dirty="0">'
                    f'<a:solidFill><a:srgbClr val="{p.color}"/></a:solidFill>'
                    f'<a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/>'
                    f'</a:rPr><a:t>{xml_esc(p.text)}</a:t></a:r>'
                )
            p_xml_list.append(f"<a:p>{ppr}{runs_xml}</a:p>")

        l_ins, t_ins = emu(pad_lr), emu(pad_tb)
        self.shapes.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Text{sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'{fill_xml}<a:ln><a:noFill/></a:ln>'
            f'</p:spPr>'
            f'<p:txBody>'
            f'<a:bodyPr wrap="square" lIns="{l_ins}" tIns="{t_ins}" rIns="{l_ins}" bIns="{t_ins}" anchor="{valign}"/>'
            f'<a:lstStyle/>{"".join(p_xml_list)}'
            f'</p:txBody>'
            f'</p:sp>'
        )

    def add_image_fit(self, img_path: Path, x: float, y: float, w: float, h: float):
        """Place clean single-panel chart directly on pure white slide preserving native aspect ratio."""
        with Image.open(img_path) as im:
            pw, ph = im.size
        img_ratio = pw / ph
        box_ratio = w / h
        if img_ratio > box_ratio:
            fw = w
            fh = w / img_ratio
        else:
            fh = h
            fw = h * img_ratio
        fx = x + (w - fw) / 2.0
        fy = y + (h - fh) / 2.0

        rid = f"rIdImg{len(self.images) + 1}"
        self.images.append((rid, img_path))
        sid = self._id()
        self.shapes.append(
            f'<p:pic>'
            f'<p:nvPicPr><p:cNvPr id="{sid}" name="{xml_esc(img_path.stem)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(fx)}" y="{emu(fy)}"/><a:ext cx="{emu(fw)}" cy="{emu(fh)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'</p:spPr>'
            f'</p:pic>'
        )

    def add_booktabs_table(
        self, x: float, y: float, w: float, h: float,
        headers: List[str], rows: List[List[str]],
        col_widths: List[float], font_size: float = 11.5,
    ):
        """Minimalist academic booktabs-style table (horizontal rules only, pure white)."""
        sid = self._id()
        total_w = sum(col_widths)
        grid_cols = "".join(f'<a:gridCol w="{emu(w * cw / total_w)}"/>' for cw in col_widths)
        n_rows = len(rows) + 1
        row_h = emu(h / n_rows)

        def cell(text: str, bold: bool, top_w: int = 0, bot_w: int = 0, top_col: str = C_CHARCOAL, bot_col: str = C_RULE):
            lines = text.splitlines() or [""]
            p_parts = []
            for li, ln in enumerate(lines):
                sz = int((font_size if li == 0 else font_size - 1.5) * 100)
                is_b = bold and (li == 0)
                b_attr = ' b="1"' if is_b else ""
                col = (C_CHARCOAL if is_b else (C_MUTED if li > 0 else C_BODY))
                p_parts.append(
                    f'<a:p><a:pPr algn="l"/>'
                    f'<a:r><a:rPr lang="zh-CN" sz="{sz}"{b_attr} dirty="0">'
                    f'<a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
                    f'<a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/>'
                    f'</a:rPr><a:t>{xml_esc(ln)}</a:t></a:r></a:p>'
                )
            ln_t = f'<a:lnT w="{top_w}"><a:solidFill><a:srgbClr val="{top_col}"/></a:solidFill></a:lnT>' if top_w else '<a:lnT><a:noFill/></a:lnT>'
            ln_b = f'<a:lnB w="{bot_w}"><a:solidFill><a:srgbClr val="{bot_col}"/></a:solidFill></a:lnB>' if bot_w else '<a:lnB><a:noFill/></a:lnB>'
            return (
                f'<a:tc>'
                f'<a:txBody><a:bodyPr anchor="ctr"/><a:lstStyle/>{"".join(p_parts)}</a:txBody>'
                f'<a:tcPr marL="60000" marR="60000" marT="40000" marB="40000" anchor="ctr">'
                f'<a:lnL><a:noFill/></a:lnL><a:lnR><a:noFill/></a:lnR>{ln_t}{ln_b}'
                f'<a:solidFill><a:srgbClr val="{C_WHITE}"/></a:solidFill>'
                f'</a:tcPr></a:tc>'
            )

        trs = [
            f'<a:tr h="{row_h}">'
            + "".join(cell(ht, True, top_w=19050, bot_w=12700, top_col=C_CHARCOAL, bot_col=C_CHARCOAL) for ht in headers)
            + "</a:tr>"
        ]
        for idx, r in enumerate(rows):
            is_last = idx == len(rows) - 1
            trs.append(
                f'<a:tr h="{row_h}">'
                + "".join(
                    cell(val, ci == 0, top_w=0, bot_w=19050 if is_last else 6350,
                         bot_col=C_CHARCOAL if is_last else C_RULE)
                    for ci, val in enumerate(r)
                )
                + "</a:tr>"
            )

        self.shapes.append(
            f'<p:graphicFrame>'
            f'<p:nvGraphicFramePr><p:cNvPr id="{sid}" name="Table{sid}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1"/><a:tblGrid>{grid_cols}</a:tblGrid>{"".join(trs)}</a:tbl>'
            f'</a:graphicData></a:graphic></p:graphicFrame>'
        )

    def add_stanford_header(self, section: str, title: str):
        """Classic Stanford CS lecture header: pure white, Cardinal accent, crisp title, thin hairline."""
        self.add_line_rect(0.0, 0.0, 13.333, 0.055, fill=C_CARDINAL)
        self.add_textbox(
            0.70, 0.24, 6.0, 0.28,
            [Paragraph(section, size=10.5, bold=True, color=C_CARDINAL, space_after=0)],
            pad_lr=0, pad_tb=0, valign="ctr", count_text=False
        )
        self.add_textbox(
            0.70, 0.54, 11.93, 0.56,
            [Paragraph(title, size=24.0, bold=True, color=C_CHARCOAL, space_after=0)],
            pad_lr=0, pad_tb=0, valign="ctr", count_text=False
        )
        self.add_line_rect(0.70, 1.16, 11.93, 0.015, fill=C_RULE)

        # Minimal footer
        self.add_textbox(
            0.70, 7.06, 9.0, 0.28,
            [Paragraph("量化金融与深度学习 · Factor-Feedback-Lab", size=9.5, color=C_MUTED, space_after=0)],
            pad_lr=0, pad_tb=0, valign="ctr", count_text=False
        )
        self.add_textbox(
            11.4, 7.06, 1.23, 0.28,
            [Paragraph(f"{self.index} / {self.total_slides}", size=9.5, color=C_MUTED, align="r", space_after=0)],
            pad_lr=0, pad_tb=0, valign="ctr", count_text=False
        )

    def add_bottom_note(self, text: str, highlight: str = ""):
        """Single subtle bottom takeaway line — zero heavy colored boxes."""
        self.add_line_rect(0.70, 6.48, 11.93, 0.012, fill=C_RULE)
        if highlight:
            p = Paragraph("", size=12.5, space_after=0, runs=[
                (highlight + "  ", True, C_CARDINAL, 12.5),
                (text, False, C_BODY, 12.5),
            ])
        else:
            p = Paragraph(text, size=12.5, color=C_BODY, space_after=0)
        self.add_textbox(0.70, 6.56, 11.93, 0.40, [p], pad_lr=0, pad_tb=0, valign="ctr")

    def to_xml(self) -> str:
        bg_xml = f'<p:bg><p:bgPr><a:solidFill><a:srgbClr val="{C_WHITE}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:cSld>{bg_xml}<p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            f'{"".join(self.shapes)}'
            '</p:spTree></p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
            '</p:sld>'
        )

    def notes_xml(self) -> str:
        note_paras = [
            f'<a:p><a:r><a:rPr lang="zh-CN" sz="1200" dirty="0"/><a:t>{xml_esc(line)}</a:t></a:r></a:p>'
            for line in (self.notes or "").splitlines()
        ] or ['<a:p><a:endParaRPr lang="zh-CN"/></a:p>']
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
            '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/>{"".join(note_paras)}</p:txBody></p:sp>'
            '</p:spTree></p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
            '</p:notes>'
        )


def build_slides() -> List[SlideBuilder]:
    slides: List[SlideBuilder] = []

    # ------------------------------------------------------------------
    # Slide 1: Pure White Stanford Title Slide (00:00 - 00:25, 0:25)
    # ------------------------------------------------------------------
    s1 = SlideBuilder(
        1,
        notes="[00:00-00:25] 开场破题：方向三 AI 前沿框架探索。基于沪深 300 历史成分股与 Qlib 回测引擎，用 DeepSeek V4.1 Flash 在横跨十年的三个周期中完成受控消融与五角色交易闭环，121 项单测通过且支持零模型回放。"
    )
    s1.add_line_rect(0.0, 0.0, 13.333, 0.10, fill=C_CARDINAL)
    s1.add_textbox(
        1.0, 1.55, 11.3, 0.42,
        [Paragraph("《量化金融与深度学习》期末项目汇报  ·  方向三：AI 前沿框架探索", size=13.5, bold=True, color=C_CARDINAL, space_after=0)],
        pad_lr=0, pad_tb=0, count_text=False
    )
    s1.add_textbox(
        1.0, 2.25, 11.3, 1.80,
        [
            Paragraph("面向沪深 300 的双层自我进化因子研究", size=36.0, bold=True, color=C_CHARCOAL, space_after=10),
            Paragraph("与多智能体对抗风控交易系统", size=36.0, bold=True, color=C_CHARCOAL, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )
    s1.add_line_rect(1.0, 4.30, 2.2, 0.05, fill=C_CARDINAL)
    s1.add_textbox(
        1.0, 4.62, 11.3, 0.55,
        [Paragraph("MAP-Elites  ·  元策略递归自改进  ·  五角色对抗辩论风控  ·  Qlib 零模型回放", size=15.5, color=C_MUTED, space_after=0)],
        pad_lr=0, pad_tb=0
    )
    s1.add_textbox(
        1.0, 5.88, 11.3, 1.00,
        [
            Paragraph("汇报成员：胡示然（组长）、佴毅、赵子轩、魏鹏、吴宇凡", size=13.5, bold=True, color=C_CHARCOAL, space_after=6),
            Paragraph("实验模型：DeepSeek V4.1 Flash（high）   |   基准与框架：沪深 300 · Qlib", size=12.0, color=C_BODY, space_after=4),
            Paragraph("汇报时长：15 分钟   |   2026 年 12 月", size=11.0, color=C_MUTED, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )
    slides.append(s1)

    # ------------------------------------------------------------------
    # Slide 2: Motivation from First Principles (00:25 - 01:05, 0:40)
    # ------------------------------------------------------------------
    s2 = SlideBuilder(
        2,
        notes="[00:25-01:05] 从头讲清大模型落地 A 股量化的三大核心挑战：过拟合与高换手衰减、单智能体数值幻觉与尾部失控、回测前视偏差与收益归因混杂。"
    )
    s2.add_stanford_header("01  研究背景", "大模型量化投资面临的三大核心挑战")

    items = [
        ("01", "因子过拟合与 Alpha 衰减", "高自由度搜索易拟合噪声，高换手短反转被交易成本迅速吞噬。"),
        ("02", "单智能体幻觉与尾部失控", "单一 LLM 易误引行情数值、照抄锚定，极端波动缺乏硬风控。"),
        ("03", "前视泄漏与收益归因混杂", "缺少点时隔离与等敞口对照，难以剥离选股能力与仓位暴露。"),
    ]
    y = 1.90
    for num, head, desc in items:
        s2.add_textbox(0.90, y, 0.90, 0.95, [Paragraph(num, size=28.0, bold=True, color=C_CARDINAL, space_after=0)], pad_lr=0, pad_tb=0, valign="ctr")
        s2.add_line_rect(1.92, y + 0.14, 0.02, 0.78, fill=C_RULE)
        s2.add_textbox(
            2.20, y, 10.1, 1.05,
            [
                Paragraph(head, size=20.0, bold=True, color=C_CHARCOAL, space_after=6),
                Paragraph(desc, size=14.5, color=C_MUTED, space_after=0),
            ],
            pad_lr=0, pad_tb=0, valign="ctr"
        )
        y += 1.60
    slides.append(s2)

    # ------------------------------------------------------------------
    # Slide 3: Clear Method & Baseline Map (01:05 - 02:00, 0:55)
    # ------------------------------------------------------------------
    s3 = SlideBuilder(
        3,
        notes="[01:05-02:00] 在展开细节和图表前，先给出一张清晰的「本文方法 vs 对照组」导览图：我们把系统解耦为研究层和交易层。全文所有图表严格采用统一配色规则——本文提出的方法统一使用红系（深红主方法 + 砖红/浅红衍生池）；其余每种对比方法各有专属独立颜色（如蓝=线性研究/固定排名、青=五日反转、橙=关元策略/等敞口、炭灰=沪深300），一眼就能分清主角与对照。"
    )
    s3.add_stanford_header("01  本文方法与对照总览", "一图看懂：本文方法统一红系，其余对照各有专属色")

    # Left column: OUR METHODS (Stanford Red)
    s3.add_line_rect(0.75, 1.68, 5.60, 0.06, fill=C_CARDINAL)
    s3.add_textbox(
        0.75, 1.92, 5.60, 4.30,
        [
            Paragraph("本文提出的方法（全文统一红系）", size=19.5, bold=True, color=C_CARDINAL, space_after=20),
            Paragraph("", size=14.5, bullet=True, space_after=18, runs=[
                ("研究层 · 双层自进化（深红）：", True, C_CHARCOAL, 14.5),
                ("MAP-Elites 多样性进化 + 元策略递归自改进与达尔文回滚。", False, C_BODY, 14.5),
            ]),
            Paragraph("", size=14.5, bullet=True, space_after=18, runs=[
                ("研究层 · ICIR / 等权正交池（砖红/浅红）：", True, C_CHARCOAL, 14.5),
                ("从本文进化档案验证期筛选低相关（|ρ|<0.65）多因子池。", False, C_BODY, 14.5),
            ]),
            Paragraph("", size=14.5, bullet=True, space_after=0, runs=[
                ("交易层 · 五角色对抗团队（深红）：", True, C_CHARCOAL, 14.5),
                ("研究员 → 2 轮红蓝多空辩论 → 经理 → 独立风控官 → Qlib 撮合。", False, C_BODY, 14.5),
            ]),
        ],
        pad_lr=0, pad_tb=0
    )

    # Right column: BASELINES & ABLATIONS (Distinct colors per method)
    s3.add_line_rect(6.95, 1.68, 5.65, 0.06, fill="2B5B84")
    s3.add_textbox(
        6.95, 1.92, 5.65, 4.30,
        [
            Paragraph("对比基线与消融组（各方法独立配色）", size=19.5, bold=True, color="2B5B84", space_after=20),
            Paragraph("", size=14.5, bullet=True, space_after=18, runs=[
                ("研究层 LLM 对照：", True, C_CHARCOAL, 14.5),
                ("线性研究（蓝，无 ReAct/进化）、关元策略（橙，单层消融）。", False, C_BODY, 14.5),
            ]),
            Paragraph("", size=14.5, bullet=True, space_after=18, runs=[
                ("研究层外部基线：", True, C_CHARCOAL, 14.5),
                ("沪深 300（炭灰）、五日反转（青）、随机搜索（浅灰）。", False, C_BODY, 14.5),
            ]),
            Paragraph("", size=14.5, bullet=True, space_after=0, runs=[
                ("交易层受控对照：", True, C_CHARCOAL, 14.5),
                ("固定排名 / 单经理（蓝）、等敞口对照（橙，剥离仓位）。", False, C_BODY, 14.5),
            ]),
        ],
        pad_lr=0, pad_tb=0
    )

    s3.add_bottom_note("前半段先看 W1/W2/W3 因子层全景与消融，后半段冻结信号检验五角色对抗交易的真实利弊。", "汇报主线：")
    slides.append(s3)

    # ------------------------------------------------------------------
    # Slide 4: System Architecture (02:00 - 03:05, 1:05)
    # ------------------------------------------------------------------
    s4 = SlideBuilder(
        4,
        notes="[02:00-03:05] 走读系统总体架构：中间是 Level-1 对象级因子进化（MAP-Elites→ReAct 6工具→研究员→Critic质检→Qlib回测）；顶部是 Level-2 元策略递归自改进（每2代审计开发期遥测改写 AgentPolicy，退化则达尔文回滚）；中间 SHA-256 冻结闸门锁闭验证集选型，此前严禁访问 Test；底部是样本外五角色对抗辩论与独立风控交易闭环。"
    )
    s4.add_stanford_header("02  系统架构", "双层自我进化研究 + 五角色对抗风控交易闭环")
    s4.add_image_fit(FIG_DIR / "01_architecture.png", 0.65, 1.34, 12.03, 5.02)
    s4.add_bottom_note("进化严格止步于 Dev，验证选型写入 SHA-256 冻结凭据后才首次打开 Test。", "防泄漏门控：")
    slides.append(s4)

    # ------------------------------------------------------------------
    # Slide 5: Method 1 - Causal AST & ReAct Diagnostics (03:05 - 03:55, 0:50)
    # ------------------------------------------------------------------
    s5 = SlideBuilder(
        5,
        notes="[03:05-03:55] 精讲研究层两个基础组件：左列因果横截面 AST，逐日点时 cs_rank/cs_zscore 与价量相关性 corr，语法级杜绝未来函数并消除量纲差异；右列 6 工具多步 ReAct 诊断引擎，强制先诊断再改写，并用确定性校验器锁死引用数值防幻觉。"
    )
    s5.add_stanford_header("02  核心机制（一）", "因果横截面 AST 与多步 ReAct 观测锚点诊断")

    s5.add_line_rect(0.80, 1.95, 0.05, 2.75, fill=C_TEAL)
    s5.add_textbox(
        1.12, 1.92, 5.25, 3.20,
        [
            Paragraph("因果横截面 AST 语言", size=20.0, bold=True, color=C_CHARCOAL, space_after=22),
            Paragraph("逐日点时横截面：cs_rank / MAD 缩尾 cs_zscore", size=15.0, bullet=True, space_after=20),
            Paragraph("20+ 价量算子（corr / ema / std），语法级禁负偏移", size=15.0, bullet=True, space_after=20),
            Paragraph("复杂度约束：深度 ≤ 6、节点 ≤ 25、规范去重", size=15.0, bullet=True, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )

    s5.add_line_rect(6.95, 1.95, 0.05, 2.75, fill=C_CARDINAL)
    s5.add_textbox(
        7.27, 1.92, 5.25, 3.20,
        [
            Paragraph("6 工具多步 ReAct 诊断", size=20.0, bold=True, color=C_CHARCOAL, space_after=22),
            Paragraph("6 工具：双基准、IC 衰减、五分组、牛熊、停牌、冗余", size=15.0, bullet=True, space_after=20),
            Paragraph("最多 4 步 Thought-Action，先定位瓶颈再改写", size=15.0, bullet=True, space_after=20),
            Paragraph("强锚点校验：引用数值误差 < 1e-4，阻断参数幻觉", size=15.0, bullet=True, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )
    slides.append(s5)

    # ------------------------------------------------------------------
    # Slide 6: Method 2 - Dual-Loop Evolution & Darwinian Rollback (03:55 - 04:45, 0:50)
    # ------------------------------------------------------------------
    s6 = SlideBuilder(
        6,
        notes="[03:55-04:45] 讲透双层自进化机制：顶部抗衰减适应度以相对沪深300净 IR 为主、叠加年化 RankICIR 并惩罚池共线性与节点复杂度；Level-1 用 12 格 MAP-Elites 保持多样性、Critic 回测前拦截偷懒微调、验证期合成正交池；Level-2 每 2 代基于 Dev 遥测版本化迭代 AgentPolicy，退化即达尔文回滚。"
    )
    s6.add_stanford_header("02  核心机制（二）", "MAP-Elites 抗衰减进化与元策略达尔文回滚")

    s6.add_textbox(
        0.75, 1.54, 11.83, 0.68,
        [Paragraph("Dev 适应度：  Fitness = 净 IR  +  0.5·RankICIR  -  0.5·max(0, max|ρ|-0.50)  -  0.03·max(0, Nodes-12)",
                   size=14.0, bold=True, color=C_CHARCOAL, align="ctr", space_after=0)],
        fill=C_TINT, pad_lr=0.10, pad_tb=0.05, valign="ctr"
    )

    s6.add_textbox(
        0.80, 2.68, 5.45, 3.55,
        [
            Paragraph("Level 1 · MAP-Elites 进化", size=19.0, bold=True, color=C_TEAL, space_after=18),
            Paragraph("12 格行为档案（3 换手 × 4 家族），变异 + 低相关交叉", size=14.5, bullet=True, space_after=16),
            Paragraph("Critic 红蓝质检：回测前拦截量纲错误与参数微调", size=14.5, bullet=True, space_after=16),
            Paragraph("验证期贪心构建 |ρ|<0.65 正交池（等权 / ICIR）", size=14.5, bullet=True, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )

    s6.add_line_rect(6.62, 2.72, 0.015, 2.55, fill=C_RULE)

    s6.add_textbox(
        6.98, 2.68, 5.55, 3.55,
        [
            Paragraph("Level 2 · 元策略自改进", size=19.0, bold=True, color=C_CARDINAL, space_after=18),
            Paragraph("版本化 AgentPolicy（v0 -> v1 -> v2）调控先验与算子", size=14.5, bullet=True, space_after=16),
            Paragraph("每 2 代仅审计 Dev 遥测，绝不触碰 Valid / Test", size=14.5, bullet=True, space_after=16),
            Paragraph("达尔文回滚门控：后续策略收益退化即自动回退", size=14.5, bullet=True, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )
    slides.append(s6)

    # ------------------------------------------------------------------
    # Slide 7: Experimental Setup - 3 Rolling Windows (04:45 - 05:30, 0:45)
    # ------------------------------------------------------------------
    s7 = SlideBuilder(
        7,
        notes="[04:45-05:30] 在 2011–2020 沪深 300 历史成分股上预登记 3 套独立滚动窗口：W1 检验 2015 股灾与 2016 熔断，W2 检验 2017 蓝筹切换与 2018 熊市，W3 作为主消融与五账户交易窗口覆盖 2020 疫情冲击。全实验统一 Qlib 费率、21 候选位等预算、沪深 300 第一基准与 DSR + 10,000 次区块自助检验。"
    )
    s7.add_stanford_header("03  实验设计", "横跨十年的三套滚动窗口与公平评测协议")
    s7.add_image_fit(FIG_DIR / "02_rolling_windows.png", 1.15, 1.32, 11.03, 4.32)

    s7.add_line_rect(0.70, 5.76, 11.93, 0.012, fill=C_RULE)
    specs = [
        ("实盘撮合", "Top30/Drop5 · 买0.05% 卖0.15%"),
        ("公平预算", "每搜索臂严格 21 候选位（3+6×3）"),
        ("第一基准", "沪深 300 指数（100% 覆盖）"),
        ("统计门控", "DSR + 10,000 次配对区块自助"),
    ]
    for i, (k, v) in enumerate(specs):
        sx = 0.70 + i * 3.04
        s7.add_textbox(
            sx, 5.88, 2.88, 0.92,
            [
                Paragraph(k, size=12.5, bold=True, color=C_CARDINAL, space_after=4),
                Paragraph(v, size=11.5, color=C_BODY, space_after=0),
            ],
            pad_lr=0, pad_tb=0
        )
    slides.append(s7)

    # ------------------------------------------------------------------
    # Slide 8: Factor 1 - Unified W1/W2/W3 OOS Returns Panorama (05:30 - 06:30, 1:00)
    # ------------------------------------------------------------------
    s8 = SlideBuilder(
        8,
        notes="[05:30-06:30] 把 W1、W2、W3 三个十年滚动窗口画到一张图里看全景！每组左侧三根是基线（炭灰沪深300、青色五日反转、浅灰随机），右侧三根红系是本文方法。一眼看清三件事：W1 股灾熔断中，本文单因子虽亏 -31%，但本文 ICIR 正交池自动把噪声单因子权重归零，逆市大赚 +28.7%（跑赢指数 +41.6 pp）；W3 疫情修复中本文双层进化 +78.2%、正交池全胜基准；W2 2017 大盘蓝筹剧烈风格切换中纯量价策略整体承压，展现自我改进的双刃剑特征。"
    )
    s8.add_stanford_header("04  因子实证（一）· 三窗口全景收益", "W1 / W2 / W3 同图全景：穿越股灾与修复，坦诚面对风格切换")
    s8.add_image_fit(FIG_DIR / "07_cross_window_returns.png", 0.65, 1.45, 7.95, 4.95)

    s8.add_line_rect(8.78, 1.75, 0.015, 4.25, fill=C_RULE)
    s8.add_textbox(
        9.05, 1.75, 3.70, 4.45,
        [
            Paragraph("三窗口全景要点", size=17.5, bold=True, color=C_CHARCOAL, space_after=20),
            Paragraph("", size=14.0, bullet=True, space_after=18, runs=[
                ("W1 股灾（正交池救场）：", True, C_CARDINAL, 14.0),
                ("ICIR 池过滤噪声单因子，逆市 +28.7%（超额 +41.6 pp）。", False, C_BODY, 14.0),
            ]),
            Paragraph("", size=14.0, bullet=True, space_after=18, runs=[
                ("W3 修复（全面胜出）：", True, C_CARDINAL, 14.0),
                ("双层进化 +78.2%（回撤 -14.2%），正交池全胜基准。", False, C_BODY, 14.0),
            ]),
            Paragraph("", size=14.0, bullet=True, space_after=0, runs=[
                ("W2 风格切换（边界）：", True, C_CHARCOAL, 14.0),
                ("17 年蓝筹抱团超出纯量价信息上限，各策略普遍承压。", False, C_BODY, 14.0),
            ]),
        ],
        pad_lr=0, pad_tb=0
    )
    slides.append(s8)

    # ------------------------------------------------------------------
    # Slide 9: Factor 2 - Unified W1/W2/W3 Split IR & Risk Gates (06:30 - 07:15, 0:45)
    # ------------------------------------------------------------------
    s9 = SlideBuilder(
        9,
        notes="[06:30-07:15] 继续把 W1、W2、W3 三个窗口的训练（Dev）、验证（Valid）、测试（Test）全三段净信息比率画到同一张图，直接给出跨周期风险诊断密码：唯有开发期与验证期 IR 同为正才稳健泛化（W1 ICIR 池 +1.30、W3 双层 +0.95、W3 ICIR 池 +0.61）；而 W1 单因子开发期 IR 为负（-0.94）仅靠验证偶然冲高，样本外立刻摔回 -1.14；W2 的 DSR 低于 0.004，同时达尔文回滚在 W1/W2 各触发 2 次提前报警。"
    )
    s9.add_stanford_header("04  因子实证（二）· 三窗口全三段 IR", "W1 / W2 / W3 泛化核验：Dev 与 Valid 同正 + 达尔文回滚门控")
    s9.add_image_fit(FIG_DIR / "08_cross_window_ir.png", 0.65, 1.45, 7.90, 4.95)

    s9.add_line_rect(8.75, 1.75, 0.015, 4.25, fill=C_RULE)
    s9.add_textbox(
        9.02, 1.75, 3.72, 4.45,
        [
            Paragraph("跨周期风险诊断", size=17.5, bold=True, color=C_CHARCOAL, space_after=20),
            Paragraph("W1 ICIR 池（+1.30）与 W3 双层/ICIR 池（+0.95 / +0.61）三段全正。", size=14.0, bullet=True, space_after=18),
            Paragraph("W1 单因子 Dev 为负（-0.94）靠验证冲高，样本外立刻跌回 -1.14。", size=14.0, bullet=True, space_after=18),
            Paragraph("W2 的 DSR ≤ 0.004，且 W1/W2 各触发 2 次达尔文回滚及时止损。", size=14.0, bullet=True, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )
    slides.append(s9)

    # ------------------------------------------------------------------
    # Slide 10: Factor 3 - Deep Ablation on W3 (Meta-Policy +38.05 pp) (07:15 - 08:15, 1:00)
    # ------------------------------------------------------------------
    s10 = SlideBuilder(
        10,
        notes="[07:15-08:15] 看清三窗口全景后，在全配置 7 臂消融窗口 W3 中拆解「元策略自改进」的真实贡献！左图看收益：深红双层自进化（+78.22%，MDD -14.2%）相对橙色关元策略消融组（+40.17%）净增 +38.05 pp！同时诚实说明，蓝色线性研究基线（+87.10%，无 ReAct 与进化档案）在 21 槽小预算单窗口中凭借低换手略高，但我们双层自进化的 20 日 RankIC（0.0645 vs 0.0583）更强，且能产出正交池穿越股灾。右图看全三段 IR：本文方法三段全正（DSR 0.51–0.64），关元策略与随机搜索验证为正但测试均转负。"
    )
    s10.add_stanford_header("04  因子实证（三）· W3 完整消融", "拆解元策略贡献：净增 +38.05 pp，三段全正且 DSR 达 0.51–0.64")
    s10.add_image_fit(FIG_DIR / "03_w3_oos_returns.png", 0.65, 1.42, 6.00, 4.82)
    s10.add_image_fit(FIG_DIR / "04_w3_split_ir.png", 6.82, 1.42, 5.88, 4.82)
    s10.add_bottom_note("开/关元策略消融净增 +38.05 pp；线性研究 (+87.1%) 小预算单窗口收益略高，但本文 20 日 IC 更强且能池化穿越危机。", "消融结论：")
    slides.append(s10)

    # ------------------------------------------------------------------
    # Slide 11: Factor 4 - Quintile Monotonicity & Anti-Decay (08:15 - 09:05, 0:50)
    # ------------------------------------------------------------------
    s11 = SlideBuilder(
        11,
        notes="[08:15-09:05] 验证进化因子的金融经济学逻辑！左图：本文 W3 双层进化与 W1 股灾 ICIR 池的五分组单调性均达完美 ρ=1.00，W1 多空年化价差 22.5%。右图：青色五日反转 20 日 RankIC 衰减近半（0.0292→0.0149），深红双层进化因子反而增强 3.1 倍至 0.0645！底部两条公式揭示微结构原理：量价背离反转与平滑低波异象。"
    )
    s11.add_stanford_header("04  因子实证（四）· 因子经济学", "完美五分组单调性（ρ=1.00）与抗 Alpha 衰减验证")
    s11.add_image_fit(FIG_DIR / "05_quintile_monotonicity.png", 0.65, 1.38, 5.85, 4.28)
    s11.add_image_fit(FIG_DIR / "06_rank_ic_horizons.png", 6.83, 1.38, 5.85, 4.28)

    s11.add_line_rect(0.70, 5.80, 11.93, 0.012, fill=C_RULE)
    s11.add_textbox(
        0.70, 5.92, 5.85, 0.92,
        [
            Paragraph("W3 量价背离反转（20日 IC 0.0645 · 增强 3.1×）", size=12.0, bold=True, color=C_CARDINAL, space_after=4),
            Paragraph("cs_zscore(-Mean(Ret20,20) - Mean(Corr(Ret5,VolRet5,20),10))", size=10.5, bold=True, color=C_CHARCOAL, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )
    s11.add_textbox(
        6.83, 5.92, 5.85, 0.92,
        [
            Paragraph("W1 平滑低波异象（日换手 3.1% · 多空价差 22.5%）", size=12.0, bold=True, color=C_CARDINAL, space_after=4),
            Paragraph("cs_rank(-EMA(Std(Ret1,60),60))", size=10.5, bold=True, color=C_CHARCOAL, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )
    slides.append(s11)

    # ------------------------------------------------------------------
    # Slide 12: Factor 5 - Cross-Window 4 Crises & Cost Sensitivity (09:05 - 09:55, 0:50)
    # ------------------------------------------------------------------
    s12 = SlideBuilder(
        12,
        notes="[09:05-09:55] 跨 W1/W2/W3 汇总两道实盘压测：左图四大历史极端危机，本文红系等权池 4/4 次全胜沪深 300，2015 股灾 ICIR 池跑赢指数 +21.3%，而青色五日反转三次跑输；右图 3× 成本+滑点压测，高换手五日反转跌至 +4.4%，本文低换手双层进化与低波池仍稳健盈利 +48.4% 与 +24.3%。"
    )
    s12.add_stanford_header("04  因子实证（五）· 跨窗口实盘压测", "等权池 4/4 次历史危机全胜指数；低换手抵御 3× 交易成本")
    s12.add_image_fit(FIG_DIR / "09_crisis_excess.png", 0.65, 1.42, 5.95, 4.82)
    s12.add_image_fit(FIG_DIR / "10_cost_sensitivity.png", 6.85, 1.42, 5.85, 4.82)
    s12.add_bottom_note("2015 股灾 ICIR 池超额 +21.3%；3× 费率+10bps 滑点下，双层进化/线性研究仍保 +48.4%/+61.3%，W1 低波池 +24.3%。", "实盘韧性：")
    slides.append(s12)

    # ------------------------------------------------------------------
    # Slide 13: Trading 1 - LEAD WITH WINS: Hallucination & COVID Defense (09:55 - 10:50, 0:55)
    # ------------------------------------------------------------------
    s13 = SlideBuilder(
        13,
        notes="[09:55-10:50] 进入下半场：冻结 W3 最优因子信号，检验本文五角色对抗风控交易团队（21 次月度调仓）。先看两大硬核治理战果：左图对 1,898 条事实引用的机器审计，红蓝辩论将错误率从单经理 8.70% 骤降至 1.95%（相对降 77.6%）；右图 2020 疫情冲击窗口，本文红柱最大回撤仅 -6.93% 砍半，且当期收益 -5.98% 居五账户首位，同等 30% 仓位跑赢等敞口对照。"
    )
    s13.add_stanford_header("05  交易实证（一）· 对抗治理与危机防御", "红蓝辩论降幻觉 77.6%；疫情冲击回撤砍半居五账户首位")
    s13.add_image_fit(FIG_DIR / "14_hallucination_rate.png", 0.75, 1.48, 5.45, 4.72)
    s13.add_image_fit(FIG_DIR / "15_covid_drawdown.png", 6.55, 1.48, 6.10, 4.72)
    s13.add_bottom_note("审计覆盖 1,898 条事实引用（错误仅 37 条）；疫情冲击团队收益 -5.98% 居首，同仓位跑赢等敞口对照 +0.82%。", "硬核治理价值：")
    slides.append(s13)

    # ------------------------------------------------------------------
    # Slide 14: Trading 2 - Bull-Market Tradeoff & Exact Attribution (10:50 - 11:50, 1:00)
    # ------------------------------------------------------------------
    s14 = SlideBuilder(
        14,
        notes="[10:50-11:50] 接下来用严谨的受控归因回答核心问题：保守风控在单边修复牛市付出了多大代价？左图诚实呈现全期五账户净值：本文红线全期收益 -3.84% 跑输固定排名（+19.10%），但全期回撤从 -30.9% 收窄至 -21.9%（缩 9.1 pp），同时暴露单经理 21/21 月 100% 照抄参考订单。右图等敞口瀑布图一秒揭晓真相：-22.94 pp 差距中有 68.5%（-15.72 pp）纯粹源于牛市低仓（均仓 27.6% vs 94.2%）的现金拖累，而非盲目选股。"
    )
    s14.add_stanford_header("05  交易实证（二）· 牛市代价与等敞口诊断", "净值与瀑布图对照：近七成收益差源于牛市低仓现金拖累")
    s14.add_image_fit(FIG_DIR / "11_trading_nav.png", 0.65, 1.45, 6.25, 4.75)
    s14.add_image_fit(FIG_DIR / "13_attribution_waterfall.png", 7.15, 1.45, 5.50, 4.75)
    s14.add_bottom_note("全期最大回撤收窄 9.1 pp（-21.9% vs -30.9%）；单经理 21/21 月 100% 照抄参考订单，团队则实现独立审议。", "受控归因洞见：")
    slides.append(s14)

    # ------------------------------------------------------------------
    # Slide 15: Trading 3 - Exposure Tracking & Risk Markout Diagnosis (11:50 - 12:45, 0:55)
    # ------------------------------------------------------------------
    s15 = SlideBuilder(
        15,
        notes="[11:50-12:45] 进一步深挖低仓拖累的精确病灶：左图展示等敞口对照账户与本文团队的逐日仓位曲线严丝合缝（平均绝对误差仅 0.11 pp），确保上述归因无偏。右图追踪独立风控官全部 32 笔干预的 20 日事后毛影响：19-05 贸易摩擦（+11.4k）与 20-01 疫情前夕（+15.9k）连环避险，除 20-07 外 20 个月累计避险 +31.7k；仅 2020-07 单月快牛急涨就踏空 -48.5k，直接锁定下一步改进靶点：趋势企稳时的自适应仓位恢复。"
    )
    s15.add_stanford_header("05  交易实证（三）· 仓位追踪与风控事后估值", "20 个月精准避险 +31.7k，精准定位单月快牛踏空病灶")
    s15.add_image_fit(FIG_DIR / "12_trading_exposure.png", 0.65, 1.45, 6.00, 4.75)
    s15.add_image_fit(FIG_DIR / "16_risk_markout.png", 6.85, 1.45, 5.85, 4.75)
    s15.add_bottom_note("等敞口仓位误差仅 0.11 pp；单月 2020-07 快牛踏空（-48.5k）是主要拖累，下一步引入趋势自适应仓位恢复。", "精准诊断与改进：")
    slides.append(s15)

    # ------------------------------------------------------------------
    # Slide 16: Transparent End-to-End Case Studies (12:45 - 13:35, 0:50)
    # ------------------------------------------------------------------
    s16 = SlideBuilder(
        16,
        notes="[12:45-13:35] 展示两条预登记无偏抽取的端到端案例：左列 W3 研究进化链（ReAct 诊断定位换手瓶颈 -> Critic 打回微调 -> Meta-Policy v0→v1 催生 +78.2% 因子 -> Gen 6 达尔文回滚）；右列实盘风控与对账铁证（2019-03-01 SZ002450 砍半避损 5,150 元；2019-02-11 SH600219 710 手卖出 Qlib 现金对账误差严格 0.00 元）。"
    )
    s16.add_stanford_header("06  全链路透明案例", "预登记无偏抽样：研究进化日志与 Qlib 实盘精确对账")

    s16.add_line_rect(0.75, 1.72, 5.55, 0.04, fill=C_TEAL)
    s16.add_textbox(
        0.75, 1.98, 5.55, 4.40,
        [
            Paragraph("研究层 · W3 进化全链", size=18.0, bold=True, color=C_CHARCOAL, space_after=22),
            Paragraph("ReAct 诊断（g1.s3）：锁定 20 日 IC 强于 1 日，瓶颈在换手", size=14.0, bullet=True, space_after=20),
            Paragraph("Critic 拦截（g2.s1）：打回参数微调，强制 AST 重构", size=14.0, bullet=True, space_after=20),
            Paragraph("Meta-Policy v0->v1：提升 corr/cs_zscore，诞 +78.2% 因子", size=14.0, bullet=True, space_after=20),
            Paragraph("达尔文回滚（Gen 6）：v2 退化时自动回退守住档案", size=14.0, bullet=True, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )

    s16.add_line_rect(6.95, 1.72, 5.65, 0.04, fill=C_CARDINAL)
    s16.add_textbox(
        6.95, 1.98, 5.65, 4.40,
        [
            Paragraph("交易层 · 风控与 0.00 元对账", size=18.0, bold=True, color=C_CHARCOAL, space_after=22),
            Paragraph("19-03-01 SZ002450：波动 70.6%、5 日涨 +25%，辩论分歧", size=14.0, bullet=True, space_after=20),
            Paragraph("风控砍半（100->50手）：后 20 日跌 -14.97%，避损 5,150 元", size=14.0, bold=True, color=C_CARDINAL, bullet=True, space_after=20),
            Paragraph("19-02-11 SH600219：卖出 710 手（2.21 元，费 235.37 元）", size=14.0, bullet=True, space_after=20),
            Paragraph("Qlib 精确对账：期末现金 605,501.21 元（误差严格 0.00 元）", size=14.0, bold=True, color=C_TEAL, bullet=True, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )
    slides.append(s16)

    # ------------------------------------------------------------------
    # Slide 17: Reproducibility, Boundaries & Team Division (13:35 - 14:20, 0:45)
    # ------------------------------------------------------------------
    s17 = SlideBuilder(
        17,
        notes="[13:35-14:20] 汇报工程复现、研究边界与小组分工：121 项单测全通过、4 份 DeepSeek 归档（1,100 文件）零模型独立回放、助教无 API Key 2 分钟可跑 demo；如实披露历史日历缺口不造价与次日收盘撮合假设；右侧为小组分工。"
    )
    s17.add_stanford_header("07  工程复现与分工", "零模型确定性回放、透明边界与小组成员分工")

    s17.add_textbox(
        0.75, 1.65, 5.15, 4.95,
        [
            Paragraph("工程验收与边界", size=18.0, bold=True, color=C_CHARCOAL, space_after=18),
            Paragraph("121 项单测通过；4 份归档（1,100 文件）零模型独立回放", size=14.0, bullet=True, space_after=16),
            Paragraph("提供 --provider demo，助教 2 分钟离线跑通全链路", size=14.0, bullet=True, space_after=16),
            Paragraph("数据边界：日历缺口不造价；次日收盘撮合未建盘口冲击", size=14.0, bullet=True, space_after=16),
            Paragraph("后续工作：趋势自适应仓位恢复 + 财报/宏观多模态特征", size=14.0, bullet=True, space_after=0),
        ],
        pad_lr=0, pad_tb=0
    )

    s17.add_textbox(6.15, 1.65, 6.50, 0.40, [Paragraph("小组成员与职责分工", size=16.5, bold=True, color=C_CHARCOAL, space_after=0)], pad_lr=0, pad_tb=0)
    s17.add_booktabs_table(
        6.15, 2.18, 6.50, 4.35,
        headers=["成员（学号）", "核心模块与职责"],
        rows=[
            ["胡示然（组长）\n2022103513", "总体架构、MAP-Elites 双层自进化与达尔文回滚"],
            ["佴毅\n2026216105", "因果横截面 AST 编译器、Qlib 双基准引擎与 DSR 指标"],
            ["赵子轩\n2026216114", "6 工具 ReAct 诊断引擎、点时市场状态与压力测试"],
            ["魏鹏\n2026216141", "五角色对抗辩论闭环、独立风控与等敞口精确对账"],
            ["吴宇凡\n2024111064", "三窗口正式采样、零模型回放验收与答辩材料制作"],
        ],
        col_widths=[1.95, 4.55],
        font_size=11.5,
    )
    slides.append(s17)

    # ------------------------------------------------------------------
    # Slide 18: Clean White Stanford Closing & Q&A (14:20 - 15:00, 0:40)
    # ------------------------------------------------------------------
    s18 = SlideBuilder(
        18,
        notes="[14:20-15:00] 三句话干脆总结：因子层双层进化有效且正交池 4/4 穿越危机；递归自改进是双刃剑须配正交池、DSR 与回滚；交易层辩论降幻觉 77.6%、风控令疫情回撤砍半，等敞口归因精准定位牛市低仓踏空。感谢各位老师并邀请提问。"
    )
    s18.add_line_rect(0.0, 0.0, 13.333, 0.10, fill=C_CARDINAL)
    s18.add_textbox(
        0.95, 0.72, 11.4, 0.62,
        [Paragraph("核心结论", size=28.0, bold=True, color=C_CHARCOAL, space_after=0)],
        pad_lr=0, pad_tb=0
    )
    s18.add_line_rect(0.95, 1.42, 11.43, 0.02, fill=C_RULE)

    conclusions = [
        ("研究层 · 双层自主进化有效", "W3 元策略净增 +38.05 pp，20 日 IC 增强 3.1×；等权正交池 4/4 次危机全胜沪深 300。"),
        ("风险层 · 递归自改进是双刃剑", "W1 正交池逆市大赚 +28.7%，W2 风格剧变暴露纯量价上限，须配正交池、DSR 与达尔文回滚。"),
        ("交易层 · 辩论降幻觉、风控有代价", "红蓝辩论降幻觉 77.6% 并破除锚定，疫情回撤砍半居首；等敞口归因锁定牛市低仓踏空靶点。"),
    ]
    cy = 1.90
    for head, body in conclusions:
        s18.add_textbox(
            0.95, cy, 11.4, 1.02,
            [
                Paragraph(head, size=18.0, bold=True, color=C_CARDINAL, space_after=5),
                Paragraph(body, size=14.5, color=C_BODY, space_after=0),
            ],
            pad_lr=0, pad_tb=0
        )
        cy += 1.24

    s18.add_line_rect(0.95, 5.78, 11.43, 0.02, fill=C_CARDINAL)
    s18.add_textbox(
        0.95, 6.04, 11.4, 0.88,
        [
            Paragraph("感谢各位老师与同学的聆听 · 欢迎批评指正！", size=22.0, bold=True, color=C_CHARCOAL, align="ctr", space_after=6),
            Paragraph("全部源码、归档账本与零模型回放脚本已随仓库提交", size=12.0, color=C_MUTED, align="ctr", space_after=0),
        ],
        pad_lr=0, pad_tb=0, valign="ctr"
    )
    slides.append(s18)

    return slides


def write_pptx(slides: List[SlideBuilder], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(slides)

    media_map = {}
    media_bytes = {}
    slide_rels_data = []
    for s in slides:
        rels = []
        for rid, img_path in s.images:
            key = img_path.resolve()
            if key not in media_map:
                mname = f"image{len(media_map) + 1}{img_path.suffix.lower()}"
                media_map[key] = mname
                media_bytes[mname] = img_path.read_bytes()
            rels.append((rid, f"../media/{media_map[key]}"))
        slide_rels_data.append(rels)

    overrides = [
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
    ]
    for i in range(1, n + 1):
        overrides.append(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>')
        overrides.append(f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>')

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        f'{"".join(overrides)}</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        '</Relationships>'
    )
    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<dc:title>Factor-Feedback-Lab 期末汇报</dc:title>'
        '<dc:creator>Factor-Feedback-Lab Team</dc:creator>'
        '<dcterms:created xsi:type="dcterms:W3CDTF">2026-12-09T00:00:00Z</dcterms:created>'
        '<dcterms:modified xsi:type="dcterms:W3CDTF">2026-12-09T00:00:00Z</dcterms:modified>'
        '</cp:coreProperties>'
    )
    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        '<Application>Factor-Feedback-Lab Presentation Builder</Application>'
        f'<Slides>{n}</Slides><Notes>{n}</Notes></Properties>'
    )

    pres_rels_items = [
        '<Relationship Id="rIdMaster1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
        '<Relationship Id="rIdNotesMaster1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>',
        '<Relationship Id="rIdTheme1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>',
    ]
    sld_ids = []
    for i in range(1, n + 1):
        rid = f"rIdSlide{i}"
        pres_rels_items.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        )
        sld_ids.append(f'<p:sldId id="{255 + i}" r:id="{rid}"/>')

    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rIdMaster1"/></p:sldMasterIdLst>'
        '<p:notesMasterIdLst><p:notesMasterId r:id="rIdNotesMaster1"/></p:notesMasterIdLst>'
        f'<p:sldIdLst>{"".join(sld_ids)}</p:sldIdLst>'
        f'<p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        '</p:presentation>'
    )
    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(pres_rels_items)}</Relationships>'
    )
    theme_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="StanfordClean">'
        '<a:themeElements><a:clrScheme name="Stanford">'
        '<a:dk1><a:srgbClr val="1F2933"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="334155"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>'
        '<a:accent1><a:srgbClr val="8C1515"/></a:accent1><a:accent2><a:srgbClr val="0E7C7B"/></a:accent2>'
        '<a:accent3><a:srgbClr val="2B5B84"/></a:accent3><a:accent4><a:srgbClr val="D9822B"/></a:accent4>'
        '<a:accent5><a:srgbClr val="6A4C93"/></a:accent5><a:accent6><a:srgbClr val="1E8E68"/></a:accent6>'
        '<a:hlink><a:srgbClr val="8C1515"/></a:hlink><a:folHlink><a:srgbClr val="64748B"/></a:folHlink>'
        '</a:clrScheme><a:fontScheme name="StanfordFont">'
        f'<a:majorFont><a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/><a:cs typeface="{FONT_MAIN}"/></a:majorFont>'
        f'<a:minorFont><a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/><a:cs typeface="{FONT_MAIN}"/></a:minorFont>'
        '</a:fontScheme><a:fmtScheme name="StanfordFmt">'
        '<a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="25400"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
        '</a:fmtScheme></a:themeElements></a:theme>'
    )
    slide_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
        '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        '</p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rIdLayout1"/></p:sldLayoutIdLst></p:sldMaster>'
    )
    slide_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdLayout1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '<Relationship Id="rIdTheme1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        '</Relationships>'
    )
    slide_layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">'
        '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
    )
    slide_layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdMaster1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        '</Relationships>'
    )
    notes_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:notesMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        '</p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '</p:notesMaster>'
    )
    notes_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdTheme1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        '</Relationships>'
    )

    files_to_write = {
        "[Content_Types].xml": content_types,
        "_rels/.rels": root_rels,
        "docProps/core.xml": core_xml,
        "docProps/app.xml": app_xml,
        "ppt/presentation.xml": pres_xml,
        "ppt/_rels/presentation.xml.rels": pres_rels,
        "ppt/theme/theme1.xml": theme_xml,
        "ppt/slideMasters/slideMaster1.xml": slide_master_xml,
        "ppt/slideMasters/_rels/slideMaster1.xml.rels": slide_master_rels,
        "ppt/slideLayouts/slideLayout1.xml": slide_layout_xml,
        "ppt/slideLayouts/_rels/slideLayout1.xml.rels": slide_layout_rels,
        "ppt/notesMasters/notesMaster1.xml": notes_master_xml,
        "ppt/notesMasters/_rels/notesMaster1.xml.rels": notes_master_rels,
    }

    for i, (s, img_rels) in enumerate(zip(slides, slide_rels_data), 1):
        files_to_write[f"ppt/slides/slide{i}.xml"] = s.to_xml()
        s_rel_items = [
            '<Relationship Id="rIdLayout" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>',
            f'<Relationship Id="rIdNotes" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{i}.xml"/>',
        ]
        for rid, target in img_rels:
            s_rel_items.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
            )
        files_to_write[f"ppt/slides/_rels/slide{i}.xml.rels"] = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(s_rel_items)}</Relationships>'
        )
        files_to_write[f"ppt/notesSlides/notesSlide{i}.xml"] = s.notes_xml()
        files_to_write[f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels"] = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdNotesMaster" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>'
            f'<Relationship Id="rIdSlide" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{i}.xml"/>'
            '</Relationships>'
        )

    for path_key, xml_str in files_to_write.items():
        ET.fromstring(xml_str.encode("utf-8"))

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path_key, xml_str in files_to_write.items():
            zf.writestr(path_key, xml_str.encode("utf-8"))
        for mname, raw in media_bytes.items():
            zf.writestr(f"ppt/media/{mname}", raw)

    print(f"Built {out_path.relative_to(ROOT)} ({n} slides, {len(media_bytes)} charts, {out_path.stat().st_size / 1024:.1f} KB)")
    for s in slides:
        print(f"  Slide {s.index:02d}: body_chars={s._char_count:3d}, imgs={len(s.images)}")


def main():
    slides = build_slides()
    write_pptx(slides, OUT_PPTX)


if __name__ == "__main__":
    main()
