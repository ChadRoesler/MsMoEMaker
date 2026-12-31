"""Training curves - the (step, loss, lr) trajectory, recorded and rendered.

Two halves of ONE contract, with the file as the boundary:

  make_curve_recorder(path)  - a TrainerCallback FACTORY (lazy transformers
    import, the same rule as the heartbeat) that appends one JSON line per
    logging step to `path`. JSONL on purpose: every line is flushed as it is
    written, so a kill mid-run keeps every step it paid for - the same reason
    the Optuna study journal is JSONL, one stage over.

  read_curves / render_curve  - pure stdlib: parse the file back and render
    loss and lr as an OVERLAID LINE CHART in a bordered panel, dual y-axes
    (left = loss, right = lr - they live on different scales, and pretending
    one axis could hold both is how charts lie). The visual language is the
    dark-mockup one:
      - Loss alone: light SQUARE corners (┌ ┐ └ ┘) in pink-red
      - LR alone: light ROUND corners (╭ ╮ ╰ ╯) in cyan
      - Shared edges: HEAVY lines (━ ┃ ┏ ┓ ┗ ┛ ┞) in gold
      - Straight crossings: DOUBLE-axis crosses (╫ / ╪) in magenta
      - Corner kisses (same cell, no shared edge, non-straight):
          ⫓ when one curve turns N->E (└/╰) and the other W->S (┐/╮)
          ⫔ when one curve turns W->N (┘/╯) and the other E->S (┌/╭)
        rendered in green
    Plus the numbers that matter below, so an ssh session can answer "did it
    converge" without a browser, a dependency or a GPU. plotext would draw
    prettier axes; this ships nothing but itself, and its output is
    deterministic enough to pin in tests.

The file is the contract: one JSON object per line, keys step/loss/lr, floats
where present. The trainers write it, `ms-moe-maker curves` reads it, and the
tests pin the shape.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

CURVE_NAME = "training_curve.jsonl"

# ── the dark mockup's palette (256-color ANSI) ──────────────────────────────
# Applied ONLY when the caller asks (the verb decides from tty-ness and
# NO_COLOR); the default render stays escape-free, so pinned tests and piped
# logs stay clean.
_RED = "\033[38;5;197m"      # Loss alone
_CYAN = "\033[38;5;45m"      # LR alone
_GOLD = "\033[38;5;220m"     # Shared path (heavy)
_MAGENTA = "\033[38;5;201m"  # Perpendicular crossing (╫ / ╪)
_GREEN = "\033[38;5;46m"     # Same-cell directional corner kiss (⫓ / ⫔)
_GRAY = "\033[38;5;250m"     # Frame & axes
_RESET = "\033[0m"

_ANSI_RE = re.compile(r"\033\[[0-9;]*m")

# ── the port tables: a cell's glyph is a function of its four edges ─────────
# Each series is traced as EDGES (horizontal between columns, vertical
# between rows). An edge used by one curve weighs 1 (light), by both curves
# 2 (heavy), and the cell derives its glyph from its (N, E, S, W) ports.
# 1-port stubs are omitted because every curve enters at col 0 and exits at
# col width-1 with >= 2 connected edges.
_BOX_GLYPHS = {
    (0, 0, 0, 0): " ",
    # Straight lines
    (0, 1, 0, 1): "─", (0, 2, 0, 2): "━", (0, 2, 0, 1): "╼", (0, 1, 0, 2): "╾",
    (1, 0, 1, 0): "│", (2, 0, 2, 0): "┃", (1, 0, 2, 0): "╽", (2, 0, 1, 0): "╿",
    # Corners: Top-Left (E, S)
    (0, 1, 1, 0): "┌", (0, 2, 1, 0): "┍", (0, 1, 2, 0): "┎", (0, 2, 2, 0): "┏",
    # Corners: Top-Right (S, W)
    (0, 0, 1, 1): "┐", (0, 0, 1, 2): "┑", (0, 0, 2, 1): "┒", (0, 0, 2, 2): "┓",
    # Corners: Bottom-Left (N, E)
    (1, 1, 0, 0): "└", (1, 2, 0, 0): "┕", (2, 1, 0, 0): "┖", (2, 2, 0, 0): "┗",
    # Corners: Bottom-Right (N, W)
    (1, 0, 0, 1): "┘", (1, 0, 0, 2): "┙", (2, 0, 0, 1): "┚", (2, 0, 0, 2): "┛",
    # T-junctions: Right-pointing (N, E, S)
    (1, 1, 1, 0): "├", (1, 2, 1, 0): "┝", (2, 1, 1, 0): "┞", (1, 1, 2, 0): "┟",
    (2, 1, 2, 0): "┠", (2, 2, 1, 0): "┡", (1, 2, 2, 0): "┢", (2, 2, 2, 0): "┣",
    # T-junctions: Left-pointing (N, S, W)
    (1, 0, 1, 1): "┤", (1, 0, 1, 2): "┥", (2, 0, 1, 1): "┦", (1, 0, 2, 1): "┧",
    (2, 0, 2, 1): "┨", (2, 0, 1, 2): "┩", (1, 0, 2, 2): "┪", (2, 0, 2, 2): "┫",
    # T-junctions: Down-pointing (E, S, W)
    (0, 1, 1, 1): "┬", (0, 1, 1, 2): "┭", (0, 2, 1, 1): "┮", (0, 2, 1, 2): "┯",
    (0, 1, 2, 1): "┰", (0, 1, 2, 2): "┱", (0, 2, 2, 1): "┲", (0, 2, 2, 2): "┳",
    # T-junctions: Up-pointing (N, E, W)
    (1, 1, 0, 1): "┴", (1, 1, 0, 2): "┵", (1, 2, 0, 1): "┶", (1, 2, 0, 2): "┷",
    (2, 1, 0, 1): "┸", (2, 1, 0, 2): "┹", (2, 2, 0, 1): "┺", (2, 2, 0, 2): "┻",
    # 4-way crosses (N, E, S, W)
    (1, 1, 1, 1): "┼", (1, 1, 1, 2): "┽", (1, 2, 1, 1): "┾", (1, 2, 1, 2): "┿",
    (2, 1, 1, 1): "╀", (1, 1, 2, 1): "╁", (2, 1, 2, 1): "╂", (2, 1, 1, 2): "╃",
    (2, 2, 1, 1): "╄", (1, 1, 2, 2): "╅", (1, 2, 2, 1): "╆", (2, 2, 1, 2): "╇",
    (1, 2, 2, 2): "╈", (2, 1, 2, 2): "╉", (2, 2, 2, 1): "╊", (2, 2, 2, 2): "╋",
}

_ROUND_CORNERS = {
    (0, 1, 1, 0): "╭",
    (0, 0, 1, 1): "╮",
    (1, 1, 0, 0): "╰",
    (1, 0, 0, 1): "╯",
}


def _wrap(glyph: str, code: str) -> str:
    return f"{code}{glyph}{_RESET}"


def _visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def make_curve_recorder(path: str):
    """Build the TrainerCallback subclass that appends each log step's
    (step, loss, lr) to `path`. Factory, not a bare class - see
    make_heartbeat_callback for why the transformers import stays lazy and
    the full callback interface is inherited rather than duck-typed."""
    from transformers import TrainerCallback

    # The stage's own output dir may not exist yet (the router writes
    # moe_trained only at the final save); the recorder owns its file's
    # home, and an empty dir does not satisfy any presence predicate.
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    class CurveRecorder(TrainerCallback):
        def __init__(self):
            super().__init__()
            # ONE CURVE PER TRAINING. The factory is only reached when the
            # stage actually trains (the skip checks return earlier), so
            # truncating here means a retrain starts a fresh file - the
            # chart then describes THIS training, not this one appended to
            # the interrupted one. (JSONL survives a kill mid-line; it must
            # not survive as two trainings glued into one curve.)
            with open(path, "w", encoding="utf-8"):
                pass

        def on_log(self, args, state, control, logs=None, **kwargs):
            entry: Dict[str, Any] = {"step": int(state.global_step)}
            logs = logs or {}
            loss = logs.get("loss")
            if loss is None and state.log_history:
                loss = state.log_history[-1].get("loss")
            if loss is not None:
                entry["loss"] = float(loss)
            lr = logs.get("learning_rate")
            if lr is not None:
                entry["lr"] = float(lr)
            # APPEND + FLUSH: a kill keeps every line already written, and a
            # truncated LAST line is skipped by read_curves, not fatal.
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
                fh.flush()
            return control

    return CurveRecorder()


def read_curves(path: str) -> List[Dict[str, Any]]:
    """Parse a curve file back into entries. A kill mid-write truncates the
    LAST line - it is skipped, not fatal, and everything before it counts.
    A missing file is the empty answer, not an error: the caller decides
    what "no curve yet" means."""
    entries = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and "step" in row:
                    entries.append(row)
    except OSError:
        return []
    return entries


def _downsample(values: List[float], width: int) -> List[float]:
    """Resample to `width` columns without inventing ghosts. LONGER series
    are bucket-MEANed: stride sampling (and plain interpolation) ALIASES a
    loss that alternates between two packed batches into a fake repeating
    sawtooth, while a mean per bucket is the anti-aliased trend. SHORTER
    series are lerp-stretched to the full width - a straight line between
    points, which is the honest picture of two measurements."""
    n = len(values)
    if not values:
        return []
    if n == width:
        return list(values)
    if n > width:
        out = []
        for i in range(width):
            lo = int(i * n / width)
            hi = int((i + 1) * n / width)
            bucket = values[lo:max(hi, lo + 1)]
            out.append(sum(bucket) / len(bucket))
        return out
    out = []
    for i in range(width):
        pos = i * (n - 1) / max(width - 1, 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        out.append(values[lo] * (1 - frac) + values[hi] * frac)
    return out


def _rows(values: List[float], height: int) -> List[int]:
    """Scale each value to a grid row, 0 = top. A flat series is a
    mid-height line - the honest picture of "no change", not a division
    blowup."""
    lo, hi = min(values), max(values)
    if hi - lo <= 0.0:
        # The same row the MID LABEL prints on, so the label actually labels
        # the line. (height//2 was the unlabeled row for even heights.)
        return [(height - 1) // 2] * len(values)
    return [round((1.0 - (v - lo) / (hi - lo)) * (height - 1))
            for v in values]


def _trace_edges(rows: List[int], width: int, height: int):
    """Trace one series into an EDGE graph: h_edges between columns (including
    left entry at index 0 and right exit at index width), v_edges between
    rows, plus the cells the line visits. Every cell has >= 2 connected edges
    so stubs can never occur."""
    h_edges = [[0] * (width + 1) for _ in range(height)]
    v_edges = [[0] * width for _ in range(height - 1)]
    visited = [[False] * width for _ in range(height)]

    h_edges[rows[0]][0] = 1
    for x in range(width):
        y0 = rows[x]
        visited[y0][x] = True
        if x + 1 < width:
            y1 = rows[x + 1]
            step = 1 if y1 > y0 else -1
            for y in range(y0, y1, step):
                v_edges[min(y, y + step)][x] = 1
                visited[y + step][x] = True
            h_edges[y1][x + 1] = 1
            visited[y1][x + 1] = True
    h_edges[rows[-1]][width] = 1

    return h_edges, v_edges, visited


def _chart(a: Optional[List[float]], b: Optional[List[float]], width: int,
           height: int, color: bool = False) -> List[str]:
    """The overlaid dual-axis chart BODY (no frame), drawn from EDGES.
    `a` is the loss series (left axis, square corners), `b` the lr series
    (right axis, round corners); either may be None.
    - Shared edges (both curves traverse the exact same edge) -> HEAVY (━ ┃ ┏ ┓ ┗ ┛ ┞) in GOLD.
    - Perpendicular straight crossing (one curve goes N-S, the other E-W without
      sharing an edge) -> DOUBLE on Loss's axis (╫ or ╪) in MAGENTA.
    - Corner kiss (both curves occupy the cell without sharing an edge, and
      neither goes straight across):
        ⫓ when one curve turns N->E (└/╰) and the other W->S (┐/╮)
        ⫔ when one curve turns W->N (┘/╯) and the other E->S (┌/╭)
      rendered in GREEN.
    - Single curve -> Light square (Loss, RED) or light round (LR, CYAN).
    """
    empty_h = [[0] * (width + 1) for _ in range(height)]
    empty_v = [[0] * width for _ in range(height - 1)]
    empty_vis = [[False] * width for _ in range(height)]

    lh, lv, l_vis = (_trace_edges(_rows(a, height), width, height)
                     if a is not None else (empty_h, empty_v, empty_vis))
    rh, rv, r_vis = (_trace_edges(_rows(b, height), width, height)
                     if b is not None else (empty_h, empty_v, empty_vis))

    # ONLY edges traversed by BOTH curves get weight 2 (heavy).
    h_w = [[lh[r][c] + rh[r][c] for c in range(width + 1)]
           for r in range(height)]
    v_w = [[lv[r][c] + rv[r][c] for c in range(width)]
           for r in range(height - 1)]
    both_cell = [[l_vis[r][c] and r_vis[r][c] for c in range(width)]
                 for r in range(height)]

    def ports_of(r: int, c: int, h_arr, v_arr):
        n = v_arr[r - 1][c] if r > 0 else 0
        e = h_arr[r][c + 1]
        s = v_arr[r][c] if r < height - 1 else 0
        w = h_arr[r][c]
        return (n, e, s, w)

    body = []
    for r in range(height):
        cells = []
        for c in range(width):
            ports = ports_of(r, c, h_w, v_w)
            if ports == (0, 0, 0, 0):
                cells.append(" ")
                continue

            is_both = both_cell[r][c]
            has_shared_edge = 2 in ports

            if is_both and not has_shared_edge:
                lp = ports_of(r, c, lh, lv)
                rp = ports_of(r, c, rh, rv)
                l_straight_v = bool(lp[0] and lp[2] and not lp[1] and not lp[3])
                l_straight_h = bool(lp[1] and lp[3] and not lp[0] and not lp[2])
                r_straight_v = bool(rp[0] and rp[2] and not rp[1] and not rp[3])
                r_straight_h = bool(rp[1] and rp[3] and not rp[0] and not rp[2])

                if l_straight_v and r_straight_h:
                    glyph = "╫"
                    tint = _MAGENTA
                elif l_straight_h and r_straight_v:
                    glyph = "╪"
                    tint = _MAGENTA
                else:
                    # Directional corner kiss (no shared edge, non-straight):
                    #   ⫓ when one curve turns N->E (└/╰) and the other W->S (┐/╮)
                    #   ⫔ when one curve turns W->N (┘/╯) and the other E->S (┌/╭)
                    ne = (1, 1, 0, 0)
                    sw = (0, 0, 1, 1)
                    if (lp == ne and rp == sw) or (rp == ne and lp == sw):
                        glyph = "⫓"
                    else:
                        glyph = "⫔"
                    tint = _GREEN
                cells.append(_wrap(glyph, tint) if color else glyph)
                continue

            if not is_both and r_vis[r][c] and ports in _ROUND_CORNERS:
                glyph = _ROUND_CORNERS[ports]
            else:
                glyph = _BOX_GLYPHS[ports]

            if is_both:
                cells.append(_wrap(glyph, _GOLD) if color else glyph)
            elif l_vis[r][c]:
                cells.append(_wrap(glyph, _RED) if color else glyph)
            else:
                cells.append(_wrap(glyph, _CYAN) if color else glyph)
        body.append("".join(cells))
    return body


def _axis_values(values: List[float], height: int) -> List[float]:
    lo, hi = min(values), max(values)
    if hi - lo <= 0.0:
        return [lo] * height
    return [hi - (hi - lo) * r / max(height - 1, 1) for r in range(height)]


def _stats(losses: List[float], lrs: List[float]) -> str:
    parts = []
    if losses:
        parts.append(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}"
                     f" (min {min(losses):.3f} max {max(losses):.3f})")
    if lrs:
        parts.append(f"lr {lrs[0]:.2e} -> {lrs[-1]:.2e}")
    return "    " + "   ".join(parts) if parts else ""


def render_curve(entries: List[Dict[str, Any]], label: str,
                 width: int = 60, height: int = 10,
                 color: bool = False) -> str:
    """Render one curve file as the framed dark-mockup panel: title bar,
    dual axes with tick glyphs, the square/round/heavy+double+kiss chart,
    and the legend box. Plus the numbers that matter. Deterministic - same
    entries, same bytes - so the tests pin the output."""
    losses = [e["loss"] for e in entries if e.get("loss") is not None]
    lrs = [e["lr"] for e in entries if e.get("lr") is not None]
    steps = [e.get("step", 0) for e in entries]

    if not losses and not lrs:
        return f"{label}  (nothing recorded)"

    losses = _downsample(losses, width)
    lrs = _downsample(lrs, width)
    smin, smax = (min(steps), max(steps)) if steps else (0, 0)

    dual = bool(losses) and bool(lrs)
    if dual:
        body = _chart(losses, lrs, width, height, color=color)
        left_vals = _axis_values(losses, height)
        right_vals = _axis_values(lrs, height)
    elif losses:
        body = _chart(losses, None, width, height, color=color)
        left_vals = _axis_values(losses, height)
        right_vals = []
    else:
        # lr alone rides in the RIGHT slot so it keeps its round corners
        # and its cyan ownership - the left slot stays empty.
        body = _chart(None, lrs, width, height, color=color)
        left_vals = _axis_values(lrs, height)
        right_vals = []

    # The title, ANSI-width aware so color codes cannot skew the centering.
    loss_word = _wrap("Loss", _RED) if color else "Loss"
    lr_word = _wrap("Learning Rate (LR)", _CYAN) if color else \
        "Learning Rate (LR)"
    title = (f"{label} — {loss_word} vs. {lr_word} "
             f"(Steps {smin}-{smax})")
    inner = max(width + 20, _visible_len(title) + 2, 46)
    extra = inner - 20 - width
    bar = "━" * inner

    lines: List[str] = []
    g = lambda t: _wrap(t, _GRAY) if color else t  # noqa: E731 - frame tint

    lines.append(g("┏" + bar + "┓"))
    pad = inner - _visible_len(title)
    lines.append(g("┃") + " " * (pad // 2) + title
                 + " " * (pad - pad // 2) + g("┃"))
    lines.append(g("┣" + bar + "┫"))
    lines.append(g("┃") + " " * inner + g("┃"))

    for r, row in enumerate(body):
        left = g(f"{left_vals[r]:8.4f} ┤")
        right = g(f"├ {right_vals[r]:.5f} ") if right_vals else " " * 10
        lines.append(g("┃") + left + row + " " * extra + right + g("┃"))

    # The x-axis: Loss/LR labels at the axis ends, then the step ticks.
    bottom = (f"   {_wrap('Loss', _RED) if color else 'Loss'}  "
              f"{g('└' + '─' * width + '┘')}   "
              f"{_wrap('LR', _CYAN) if color else 'LR'}    ")
    lines.append(g("┃") + bottom + " " * (inner - _visible_len(bottom)) + g("┃"))
    x_start, x_end = str(smin), str(smax)
    x_ticks = (" " * 10 + x_start + " " * (width - len(x_start)
                                           - len(x_end)) + x_end + " " * 10)
    lines.append(g("┃") + x_ticks + " " * (inner - len(x_ticks)) + g("┃"))
    lines.append(g("┃") + " " * inner + g("┃"))

    # The legend box, centered under the frame through two ┳ joints.
    if dual:
        leg_w = 42
        leg_l = (inner - leg_w - 2) // 2
        leg_r = inner - leg_w - 2 - leg_l
        lines.append(g("┗" + "━" * leg_l + "┳" + "━" * leg_w + "┳"
                       + "━" * leg_r + "┛"))
        lines.append(" " * (leg_l + 1) + g("┃") + "  "
                     + (_wrap("┌┐", _RED) if color else "┌┐") + " Loss   "
                     + (_wrap("╭╮", _CYAN) if color else "╭╮") + " LR   "
                     + (_wrap("┏┓", _GOLD) if color else "┏┓") + " Both   "
                     + (_wrap("╫", _MAGENTA) if color else "╫")
                     + (_wrap("⫓", _GREEN) if color else "⫓") + " Cross    "
                     + g("┃"))
        lines.append(" " * (leg_l + 1) + g("┃") + "  "
                     + (_wrap("└┘", _RED) if color else "└┘") + "        "
                     + (_wrap("╰╯", _CYAN) if color else "╰╯") + "      "
                     + (_wrap("┗┛", _GOLD) if color else "┗┛") + "                    "
                     + g("┃"))
        lines.append(" " * (leg_l + 1) + g("┗" + "━" * leg_w + "┛"))
    else:
        lines.append(g("┗" + bar + "┛"))
        name = "Loss" if losses else "LR"
        glyph = "┌┐" if losses else "╭╮"
        code = _RED if losses else _CYAN
        lines.append(" " * 12
                     + (_wrap(glyph, code) if color else glyph)
                     + f" {name}")

    stats = _stats([e["loss"] for e in entries
                    if e.get("loss") is not None],
                   [e["lr"] for e in entries if e.get("lr") is not None])
    if stats:
        lines.append(stats)
    return "\n".join(lines)
