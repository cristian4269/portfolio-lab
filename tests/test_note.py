"""The two-page note (docs/research-note.html, printed to docs/research-note.pdf) repeats
research/REPORT.md and adds no number of its own (plans/step-10-polish-plan.md, F23)."""

import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"[−+]?\d[\d,.]*\d%?|[−+]?\d%?")


class Note(HTMLParser):
    """The note's text without its styles, and the cells of each table row."""

    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self.rows: list[list[str]] = []
        self.skip = self.cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.skip = self.skip or tag == "style"
        if tag == "tr":
            self.rows.append([])
        if tag == "td":
            self.cell = True
            self.rows[-1].append("")

    def handle_endtag(self, tag: str) -> None:
        self.skip = self.skip and tag != "style"
        self.cell = self.cell and tag != "td"

    def handle_data(self, data: str) -> None:
        if self.skip:
            return
        self.text.append(data)
        if self.cell:
            self.rows[-1][-1] += data


def note() -> Note:
    parser = Note()
    parser.feed((ROOT / "docs" / "research-note.html").read_text(encoding="utf-8"))
    return parser


def report() -> str:
    return (ROOT / "research" / "REPORT.md").read_text(encoding="utf-8")


def test_every_row_of_the_notes_tables_is_a_row_of_the_reports():
    theirs = [[c.strip() for c in x.strip("|").split("|")] for x in report().splitlines()]
    rows = [r for r in note().rows if r]
    assert len(rows) == 4 + 5 + 3
    for row in rows:  # the note may leave out columns, never change or reorder one
        assert any(_in_order(row, line) for line in theirs), row


def test_every_number_in_the_note_is_in_the_report():
    known = set(NUMBER.findall(report()))
    axis = {"−0.4", "−0.2", "+0.2", "+0.4"}  # the forest plot's ticks
    unknown = set(NUMBER.findall(" ".join(note().text))) - known - axis
    assert not unknown


def _in_order(cells: list[str], line: list[str]) -> bool:
    rest = iter(line)
    return all(c in rest for c in cells)
