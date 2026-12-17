"""실험 #5 손해 조건 지도용 Colab 노트북을 현재 작업 트리 소스로 만든다.

설치·소스 복원 셀은 실험 #3 노트북(make_colab.cells)과 같고, 설정·실행·결과 셀만 바꾼다.
예: python paper_repro/make_grid_colab.py  →  colab_exp5_harm_map.ipynb
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_repro.make_colab import cells as base_cells  # noqa: E402

NAME = "colab_exp5_harm_map.ipynb"


def cells(payload=None):
    out = base_cells("B1", payload)
    assert [kind for kind, _ in out] == ["markdown", "code", "code", "markdown", "code", "markdown", "code",
                                         "markdown", "code", "markdown"], "make_colab 셀 구성이 바뀌었습니다"
    out[0] = ("markdown", """# 실험 #5 — CLIP TTA 손해 조건 지도 (방법 × 학습률)

**이 파일 하나를 Colab에 올리고** GPU 런타임을 고른 뒤 위에서부터 실행하세요.

- Tent·ETA·SAR (ViT-B/16)를 논문 학습률의 0.3·1·3·10·30배로 돌려 zero-shot보다 나빠지는 조건을 찾습니다.
- 보정용 클래스 400개 스트림, 노이즈 손상 3개 전체(실행당 60,000장).
- seed 301은 격자 15칸 전체, seed 302는 결과가 갈리는 경계 5칸(`CELLS`)만 돕니다. 끝난 실행은 건너뜁니다.
- 이미 seed 301 15칸과 seed 302 ×0.3 칸이 끝났다면 남은 것은 5실행, 약 30분(+설치 10~15분)입니다.
- 실행이 끝날 때마다 요약 표와 그림이 갱신됩니다.
- 세션이 끊기면 같은 설정으로 다시 실행하세요. 끝난 실행은 건너뛰고 끊긴 실행은 이어서 돕니다.
- 탐색 실험입니다.""")
    out[1] = ("code", """# 사용자 설정
STUDY = 'motivating_exp5_harm_map'       # 설정을 바꾸면 새 이름 (seed 추가는 같은 이름 가능)
METHODS = ['tent', 'eta', 'sar']
MULTS = [0.3, 1.0, 3.0, 10.0, 30.0]      # 논문 학습률 배수: Tent·ETA 0.00025, SAR 0.001
SEEDS = [301, 302]
CELLS = ['eta:3', 'eta:10', 'sar:1', 'sar:3', 'sar:10']  # 이 칸만 돈다(방법:배수). None이면 격자 전체
DATA_REVISION = None                     # None이면 처음 받은 HF SHA를 고정해 재사용
PHASE = 'grid'                           # 설치 셀에서 GPU 확인용
""")
    out[7] = ("markdown", """## 격자 실행 / 재개

실행 순서: seed 301 → seed 302, 각 seed 안에서 배수 → 방법. `CELLS`에 없는 칸과 끝난 실행은 건너뜁니다.""")
    out[8] = ("code", """command = [sys.executable, str(REPO/'paper_repro/run_grid.py'), '--python', str(VPY),
           '--out', str(OUT), '--methods', *METHODS, '--mults', *map(repr, MULTS),
           '--seeds', *map(str, SEEDS)]
if CELLS:
    command += ['--cells', *CELLS]
if DATA_REVISION is not None:
    command += ['--data_revision', DATA_REVISION]
run_notebook_command(command)
""")
    out[9] = ("markdown", """## 결과 보기

`grid_summary.md`(표), `grid_summary.json`(전체 수치), `grid_heatmap.png`(칸별 평균 Δ),
`grid_traces_<방법>.png`(구간별 Δ)가 Drive의 `STUDY` 폴더에 저장됩니다. 폴더째 공유해 주시면 분석을 이어 갑니다.""")
    out.append(("code", """from IPython.display import Markdown, Image, display
display(Markdown((OUT/'grid_summary.md').read_text(encoding='utf-8')))
for name in ['grid_heatmap.png'] + [f'grid_traces_{m}.png' for m in METHODS]:
    if (OUT/name).exists():
        display(Image(str(OUT/name)))
"""))
    return out


def write(name=NAME, payload=None):
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(accelerator="GPU", colab=dict(provenance=[]),
                                  kernelspec=dict(name="python3", display_name="Python 3")),
                    cells=[])
    for index, (kind, text) in enumerate(cells(payload)):
        cell = dict(cell_type=kind, id=f"cell-{index:02d}", metadata={}, source=text.splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        notebook["cells"].append(cell)
    (ROOT / name).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    write()
