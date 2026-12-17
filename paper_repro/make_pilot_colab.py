"""실험 #4 소규모 파일럿용 Colab 노트북을 현재 작업 트리 소스로 만든다.

설치·소스 복원 셀은 실험 #3 노트북(make_colab.cells)과 같고, 설정·실행·결과 셀만 바꾼다.
예: python paper_repro/make_pilot_colab.py  →  colab_exp4_pilot.ipynb
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_repro.make_colab import cells as base_cells  # noqa: E402

NAME = "colab_exp4_pilot.ipynb"


def cells(payload=None):
    out = base_cells("B1", payload)
    assert [kind for kind, _ in out] == ["markdown", "code", "code", "markdown", "code", "markdown", "code",
                                         "markdown", "code", "markdown"], "make_colab 셀 구성이 바뀌었습니다"
    out[0] = ("markdown", """# 실험 #4 소규모 파일럿 — SAR 학습률 사다리

**이 파일 하나를 Colab에 올리고** GPU 런타임을 고른 뒤 위에서부터 실행하세요.

- SAR ViT-B/16을 학습률 0.001(논문 값), 0.003, 0.01, 0.03으로 돌려 언제 나빠지는지 봅니다.
- 보정용 클래스 400개 스트림, 노이즈 손상 3개, 손상마다 앞 100배치(6,400장). 실행 하나에 19,200장입니다.
- 결과는 Drive의 `STUDY` 폴더에 저장되고, 끊기면 같은 설정으로 다시 실행하면 이어서 돕니다.
- 탐색 실험입니다. 확인 실험 결과로 해석하지 않습니다.""")
    out[1] = ("code", """# 사용자 설정
STUDY = 'motivating_exp4_pilot'          # 설정을 바꾸면 새 이름을 쓰세요 (seed 추가는 같은 이름 가능)
SEEDS = [301]                            # 두 번째 반복을 원하면 [301, 302]
LRS = [0.001, 0.003, 0.01, 0.03]         # 0.001 = 논문 SAR의 ViT 학습률
LIMIT_BATCHES = 100                      # 손상마다 앞 몇 배치(64장)
DATA_REVISION = None                     # None이면 처음 받은 HF SHA를 고정해 재사용
PHASE = 'pilot'                          # 설치 셀에서 GPU 확인용
""")
    out[7] = ("markdown", """## 파일럿 실행 / 재개

학습률마다 실행 하나씩, 끝난 실행은 건너뜁니다. 마지막에 요약 표와 그림을 만듭니다.""")
    out[8] = ("code", """command = [sys.executable, str(REPO/'paper_repro/run_pilot.py'), '--python', str(VPY),
           '--out', str(OUT), '--limit_batches', str(LIMIT_BATCHES),
           '--seeds', *map(str, SEEDS), '--lrs', *map(repr, LRS)]
if DATA_REVISION is not None:
    command += ['--data_revision', DATA_REVISION]
run_notebook_command(command)
""")
    out[9] = ("markdown", """## 결과 보기

`pilot_summary.md`(표), `pilot_summary.json`(전체 수치), `pilot_summary.png`(구간별 Δ와 SAR EMA)가
Drive의 `STUDY` 폴더에 저장됩니다. 폴더째 내려받아 공유해 주시면 분석을 이어 갑니다.""")
    out.append(("code", """from IPython.display import Markdown, Image, display
display(Markdown((OUT/'pilot_summary.md').read_text(encoding='utf-8')))
if (OUT/'pilot_summary.png').exists():
    display(Image(str(OUT/'pilot_summary.png')))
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
