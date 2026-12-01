"""Render the GitHub README flowchart using Pillow (python docs/draw_workflow.py)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SCALE = 2
WIDTH, HEIGHT = 960, 974
paper = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), "white")
draw = ImageDraw.Draw(paper)
ink, teal, wire = "#162e34", "#006b70", "#527179"


def font(size, bold=False):
    names = ("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size * SCALE)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans before rendering.")


def label(x, y, value, size=20, bold=False, color=ink):
    draw.text((x * SCALE, y * SCALE), value, font=font(size, bold), fill=color, anchor="mm")


def route(points, arrow=True):
    draw.line([(x * SCALE, y * SCALE) for x, y in points], fill=wire, width=3 * SCALE)
    if arrow:
        x, y = points[-1]
        draw.polygon([(x * SCALE, y * SCALE), ((x-6)*SCALE, (y-9)*SCALE),
                      ((x+6)*SCALE, (y-9)*SCALE)], fill=wire)


def box(x, y, w, h, title, *lines, fill="#f2f7f7", edge="#91adb0"):
    draw.rounded_rectangle(tuple(v*SCALE for v in (x, y, x+w, y+h)), radius=10*SCALE,
                           fill=fill, outline=edge, width=2*SCALE)
    label(x+w/2, y+23, title, 23, True)
    for index, line in enumerate(lines):
        label(x+w/2, y+52+index*24, line, 20)


label(240, 29, "Model training", 27, True, teal)
label(720, 29, "Candidate generation", 27, True, teal)
box(20, 58, 440, 90, "Join the two workbooks", "Match molecular IDs and verify target units.")
box(500, 58, 440, 90, "Generate structures from seeds", "Apply allowed edits, including red-shift edits.")
for x in (240, 720):
    route([(x, 148), (x, 171)])
box(20, 172, 440, 96, "Assemble training features", "Combine workbook descriptors with", "geometry and electronic features.")
box(500, 172, 440, 96, "Optimize candidate geometries", "The archived run used GFN2-xTB.")
for x in (240, 720):
    route([(x, 268), (x, 291)])
box(20, 292, 440, 96, "Fit a model for each property", "Assess transfer by holding out scaffold", "families and molecular cores.")
box(500, 292, 440, 96, "Assemble candidate features", "Match the training columns and reuse", "cached calculations where available.")
route([(240, 388), (240, 409), (720, 409), (720, 388)], False)
route([(480, 409), (480, 432)])
box(200, 433, 560, 96, "Predict properties and uncertainties", "Score each candidate for the design objective", "and check its applicability to the training set.")
route([(480, 529), (480, 552)])
box(200, 553, 560, 77, "Check feasibility across the scored pool", "Full predictions are saved in all_scored.csv.", fill="#deefed")
route([(480, 630), (480, 650), (180, 650), (180, 675)])
route([(480, 650), (655, 650), (655, 675)])
box(20, 676, 320, 94, "Pool fails the check", "Save infeasible_candidates.csv", "and stop before ranking.", fill="#fbf1e9", edge="#bd9c86")
box(370, 676, 570, 94, "Feasible scores remain", "Apply the queue and ranking rules separately.", fill="#e9f4f2")
route([(655, 770), (655, 796), (425, 796), (425, 821)])
route([(655, 796), (784, 796), (784, 821)])
box(235, 822, 380, 124, "Rank and select for diversity", "Save eligible candidates. If none", "pass the ranking filters, report", "which filters blocked selection.")
box(637, 822, 303, 124, "Build follow-up queues", "Assign eligible candidates to", "exploit, explore and control", "queues.")
paper.save(Path(__file__).with_name("v24-workflow.png"), optimize=True)
