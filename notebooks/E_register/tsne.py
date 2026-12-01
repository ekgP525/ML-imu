"""E. t-SNE 임베딩 시각화 (폰 실험 대체 = WBV 휠체어 데이터)

그림 (notebooks/E_register/figs/tsne.png)
  (A) 공통 공간: 공개 데이터 8종 전체로 학습한 FeatureMLP(B)의 임베딩에 공개 8종 + WBV 5종을 함께 투영
      → 다른 기기·다른 바닥(도메인 차이)이 학습 공간 어디에 떨어지는지
  (B) WBV 내부: WBV 아는 표면 3종으로 학습한 FeatureMLP 임베딩 (wbv_enroll.py와 같은 특성 ABC)
      → 새 표면(tiled_floor, carpet)이 아는 표면과 얼마나 겹치는지 (미등록 판별·등록이 어려운 이유)
표 (figs/tsne_nearest.md)
  (A) 공간에서 WBV 표면별로 가장 가까운 공개 재질 prototype 비율

단위 맞추기 (WBV 원본 단위가 코드에 없어 값 크기로 판단한 가정)
  공개: 각속도 rad/s, 가속도 m/s² (중력 포함) / WBV: 각속도 deg/s, 가속도 g (중력 제거)
  → WBV 각속도 × π/180, 가속도 × 9.81. 중력·센서 방향에 따른 평균 차이는 채널 평균 특성을 빼서(ABC-mean) 피한다.
  센서 축 방향은 맞추지 않았다 (두 데이터의 장착 방향 정보 없음).

실행 (레포 루트, Windows는 PYTHONUTF8=1)
  python notebooks/E_register/tsne.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path += [str(ROOT / "src"), str(ROOT / "notebooks" / "B_classic"), str(ROOT / "notebooks" / "D_ood")]
from b_classic import FeatureMLP, select_features  # noqa: E402
from features import extract_features  # noqa: E402
from recordings import MODE, load_dataset  # noqa: E402
from wbv_preprocess import LABELS as WBV_LABELS, load_processed  # noqa: E402

SEED = 42
N_PUBLIC = 4000                       # 공개 데이터는 재질 비율을 유지해 일부만 그린다 (t-SNE 시간·가독성)
FIGS = Path(__file__).resolve().parent / "figs"
PUB = ["carpet", "soft_pvc", "soft_tiles", "concrete", "fine_concrete", "tiled", "hard_tiles", "wood"]
PAL8 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
WBV_KNOWN, WBV_NEW = ["tarmac", "tiled_concrete", "pavement_bricks"], ["tiled_floor", "carpet"]
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e6e6e3"
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False})


def wbv_to_public_units(W):
    W = W.copy()
    W[:, :, :3] *= np.pi / 180
    W[:, :, 3:] *= 9.81
    return W


def tsne(Z):
    return TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(Z)


def clean(ax, title):
    ax.set_title(title, fontsize=11, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)


def main():
    rng = np.random.default_rng(SEED)
    X, y, _ = load_dataset(ROOT / "data")
    W, wy, wrec, _, _ = load_processed()
    wlab = np.array(WBV_LABELS)[wy]

    # ── (A) 공개 8종 학습 공간 ──
    Fp = select_features(extract_features(X, "ABC"), "ABC-mean")
    Fw = select_features(extract_features(wbv_to_public_units(W), "ABC"), "ABC-mean")
    m_pub = FeatureMLP().fit(Fp.to_numpy(float), y)
    Zp, Zw = m_pub.embed(Fp.to_numpy(float)), m_pub.embed(Fw.to_numpy(float))
    keep = np.sort(np.concatenate([rng.choice(np.where(y == c)[0],
                                              max(1, round(N_PUBLIC * (y == c).mean())), replace=False)
                                   for c in PUB]))
    T = tsne(np.vstack([Zp[keep], Zw]))
    Tp, Tw = T[:len(keep)], T[len(keep):]

    # WBV 표면별 가장 가까운 공개 재질 prototype
    P = np.stack([Zp[y == c].mean(0) for c in PUB])
    near = np.array(PUB)[np.linalg.norm(Zw[:, None] - P[None], axis=2).argmin(1)]
    tab = pd.crosstab(pd.Series(wlab, name="WBV 표면"), pd.Series(near, name="가장 가까운 공개 재질"),
                      normalize="index").reindex(index=WBV_LABELS, columns=PUB, fill_value=0).round(2)

    # ── (B) WBV 내부 공간 ──
    Fw_abc = extract_features(W, "ABC").to_numpy(float)
    known = np.isin(wlab, WBV_KNOWN)
    m_wbv = FeatureMLP().fit(Fw_abc[known], wlab[known])
    Tb = tsne(m_wbv.embed(Fw_abc))

    # ── 그림 ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    ax = axes[0]
    yk = y[keep]
    for c, col in zip(PUB, PAL8):
        s = yk == c
        ax.scatter(Tp[s, 0], Tp[s, 1], s=6, color=col, alpha=0.55, lw=0, label=f"공개 · {c} ({MODE[c]})")
    for surf, mk, col in [(WBV_KNOWN, "x", MUTED), (WBV_NEW, "+", INK)]:
        s = np.isin(wlab, surf)
        ax.scatter(Tw[s, 0], Tw[s, 1], s=12, marker=mk, color=col, lw=0.8, alpha=0.7,
                   label=f"WBV · {'아는' if surf is WBV_KNOWN else '새'} 표면 ({', '.join(surf)})")
    clean(ax, "(A) 공개 8종으로 학습한 임베딩 공간에 WBV를 투영")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2, markerscale=2)

    ax = axes[1]
    for c, col, mk in [("tarmac", PAL8[0], "o"), ("tiled_concrete", PAL8[1], "o"), ("pavement_bricks", PAL8[2], "o"),
                       ("tiled_floor", PAL8[6], "^"), ("carpet", PAL8[7], "^")]:
        s = wlab == c
        tag = "새" if c in WBV_NEW else "아는"
        ax.scatter(Tb[s, 0], Tb[s, 1], s=8 if mk == "o" else 12, marker=mk, color=col, alpha=0.6, lw=0,
                   label=f"{tag} · {c} ({s.sum()})")
    clean(ax, "(B) WBV 아는 표면 3종으로 학습한 임베딩 (새 표면 = ▲)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=3, markerscale=2)

    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "tsne.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    (FIGS / "tsne_nearest.md").write_text(
        "# (A) 공간에서 WBV 표면별 가장 가까운 공개 재질 prototype 비율\n\n"
        "공개 8종 전체로 학습한 FeatureMLP 임베딩, 특성 ABC-mean, WBV 단위 변환(deg/s→rad/s, g→m/s²)\n\n"
        + tab.to_markdown() + "\n", encoding="utf-8")
    print(tab)
    print("saved:", FIGS / "tsne.png")


if __name__ == "__main__":
    main()
