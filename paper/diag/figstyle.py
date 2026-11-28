"""그림 공통 스타일.

색은 손으로 고르지 않고 검증된 팔레트에서 순서대로 쓴다.
  - 범주(모델·클래스 구분): CAT 을 앞에서부터. 앞 4색은 적록 색각 이상 모의에서도 이웃끼리 구분된다
    (검증기 기준 최소 ΔE 9.1). 3번(청록)·4번(노랑)은 흰 바탕과의 대비가 3:1 에 못 미치므로
    표식 모양을 다르게 주고 수치 표(CSV)를 함께 둔다.
  - 크기(EER 같은 양): 한 색의 밝기 단계(SEQ_BLUE). 값이 클수록 어둡다.
눈금선·축은 바탕보다 한 단계만 어두운 실선으로 두고, 글자는 데이터 색을 쓰지 않는다.
"""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
            "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def _mix(a: str, b: str, t: float = 0.5) -> str:
    ca, cb = (tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def seq_cmap() -> LinearSegmentedColormap:
    """클수록 어두운 파랑. 0 도 아주 옅게 칠해서, 값이 없는 칸(바탕색)과 구분되게 한다."""
    return LinearSegmentedColormap.from_list("seq_blue", [_mix(SURFACE, SEQ_BLUE[0]), *SEQ_BLUE])


def apply() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "lines.dash_capstyle": "round", "legend.frameon": False, "legend.fontsize": 8,
        "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.labelsize": 9.5,
    })


def text_on(fill_rgb) -> str:
    """채운 칸 위의 글자색: 칸의 밝기에 따라 흰색 또는 거의 검정."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in fill_rgb[:3])
    return "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.30 else INK
