"""E. enroll.py 결과(out/enroll_by_held_*.csv)로 발표용 그림과 표를 만든다.

  python notebooks/E_register/plot_enroll.py                  # mlp, fcn, fcn-center 중 결과가 있는 모델 전부
  python notebooks/E_register/plot_enroll.py --models mlp

출력 (notebooks/E_register/figs/)
  enroll_k_curve.png      k별 새 재질 인식률(new_acc) + 등록 성공률(gate)
  enroll_old_f1.png       기존 재질 macro-F1: 등록 전 / 등록 후(k=20) / 전체 재학습
  enroll_tables.md        k별 요약표, 등록 전·후·재학습 비교표, 모드 승계 표
  wbv_enroll.png, wbv_tables.md   wbv_enroll.py 결과 (스마트폰 실험 대체)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT, FIGS = HERE / "out", HERE / "figs"
COLORS = {"mlp": "#2a78d6", "fcn": "#eb6834", "fcn-center": "#1baf7a"}   # 고정 순서
BAR = {"before": "#2a78d6", "after": "#eb6834", "retrain": "#1baf7a"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e6e6e3"
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def load(model, gate):
    f = OUT / f"enroll_by_held_{model}_contiguous{'_gate' if gate else ''}.csv"
    return pd.read_csv(f) if f.exists() else None


def by_k(df):
    return df.groupby("k")[["new_acc", "enroll_success", "old_macro_f1_after", "old_to_new_rate",
                            "inherit_correct", "mode_acc", "all_macro_f1"]].mean()


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def plot_k_curve(res, models):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ends = []                                      # (y, 글자, 색) — 끝 라벨 겹침 방지용
    for m in models:
        for gate, ls, mk in [(False, "-", "o"), (True, "--", "s")]:
            df = res.get((m, gate))
            if df is None:
                continue
            k = by_k(df)
            lab = f"{m}{' + gate' if gate else ''}"
            axes[0].plot(k.index, k.new_acc, ls, marker=mk, ms=7, lw=2, color=COLORS[m], label=lab)
            ends.append([k.new_acc.iloc[-1], f"{k.new_acc.iloc[-1]:.2f}"])
            if gate:
                axes[1].plot(k.index, k.enroll_success, ls, marker=mk, ms=7, lw=2, color=COLORS[m], label=lab)
    ends.sort()
    for i in range(1, len(ends)):                  # 라벨 간격을 최소 0.035로 벌린다
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.035)
    for y, txt in ends:
        axes[0].text(20.6, y, txt, va="center", color=INK, fontsize=9)
    axes[0].set(title="새 재질 인식률 (다른 녹화 구간)", xlabel="등록 구간 수 k", ylabel="new_acc")
    axes[1].set(title="gate 사용 시 등록 성공률", xlabel="등록 구간 수 k", ylabel="enroll_success")
    for ax in axes:
        style(ax); ax.set_xticks([1, 5, 10, 20]); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / "enroll_k_curve.png", dpi=200); plt.close(fig)


def plot_old_f1(res, models, k=20):
    fig, ax = plt.subplots(figsize=(6, 4))
    w = 0.26
    for i, m in enumerate(models):
        df = res[(m, False)]
        vals = {"before": df.old_macro_f1_before.mean(),
                "after": df[df.k == k].old_macro_f1_after.mean(),
                "retrain": df.old_macro_f1_retrain.mean()}
        for j, (key, lab) in enumerate([("before", "등록 전"), ("after", f"등록 후 (k={k})"),
                                        ("retrain", "전체 재학습")]):
            x = i + (j - 1) * (w + 0.02)
            ax.bar(x, vals[key], w, color=BAR[key], label=lab if i == 0 else None)
            ax.text(x, vals[key] + 0.008, f"{vals[key]:.3f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(models)), models)
    ax.set(title="기존 재질 성능 유지 (기존 7종 macro-F1)", ylabel="macro-F1", ylim=(0, 0.6))
    style(ax); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    fig.tight_layout(); fig.savefig(FIGS / "enroll_old_f1.png", dpi=200); plt.close(fig)


def tables(res, models, k=20):
    lines = ["# E. 신규 등록 결과 요약", ""]
    for m in models:
        for gate in [False, True]:
            df = res.get((m, gate))
            if df is None:
                continue
            lines += [f"## {m}{' + gate' if gate else ''}: k별 평균 (빠진 재질 8종)", "",
                      by_k(df).round(3).to_markdown(), ""]
    rows = []
    for m in models:
        df = res[(m, False)]
        rows.append(dict(model=m, before=df.old_macro_f1_before.mean(),
                         after_k20=df[df.k == k].old_macro_f1_after.mean(),
                         retrain=df.old_macro_f1_retrain.mean(),
                         old_to_new_rate_k20=df[df.k == k].old_to_new_rate.mean()))
    lines += ["## 기존 재질 macro-F1: 등록 전 / 후 / 전체 재학습", "",
              pd.DataFrame(rows).set_index("model").round(3).to_markdown(), ""]
    for m in models:
        df = res[(m, False)]
        t = df[df.k == k][["held", "true_mode", "nearest_old", "inherit_correct", "new_acc"]]
        lines += [f"## 모드 승계 ({m}, k={k}, gate 없음)", "",
                  t.set_index("held").round(3).to_markdown(), ""]
    (FIGS / "enroll_tables.md").write_text("\n".join(lines), encoding="utf-8")


WBV_COLORS = {"feat": "#1baf7a", "mlp": "#2a78d6"}
SURF = {"tiled_floor": "#eda100", "carpet": "#e87ba4"}


def plot_wbv():
    """wbv_enroll.py 결과: k별 새 표면 인식률(표면별) + 아는 표면 F1 등록 전/후/재학습."""
    fk, fb = OUT / "wbv_enroll_by_k.csv", OUT / "wbv_base.csv"
    if not (fk.exists() and fb.exists()):
        return
    k_df, base = pd.read_csv(fk), pd.read_csv(fb).drop(columns="test_user").groupby("model").mean()
    plain = k_df[~k_df.gate]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for m, g in plain.groupby("model"):
        ax.plot(g.k, g.new_acc, "-o", ms=7, lw=2, color=WBV_COLORS[m], label=f"{m} (두 표면 평균)")
        ax.annotate(f"{g.new_acc.iloc[-1]:.2f}", (g.k.iloc[-1], g.new_acc.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    g = plain[plain.model == "mlp"]
    for s, c in SURF.items():
        ax.plot(g.k, g[f"new_acc_{s}"], ":", marker="^", ms=6, lw=1.5, color=c, label=f"mlp · {s}")
    ax.set(title="WBV 새 표면 인식률 (다른 참가자로 등록)", xlabel="등록 구간 수 k", ylabel="new_acc", ylim=(0, 1))
    ax.set_xticks([1, 5, 10, 20]); style(ax); ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax, w = axes[1], 0.26
    for i, m in enumerate(["feat", "mlp"]):
        vals = [base.loc[m, "known_f1"], plain[(plain.model == m) & (plain.k == 20)].known_f1_after.iat[0],
                base.loc[m, "retrain_known_f1"]]
        for j, (v, key, lab) in enumerate(zip(vals, ["before", "after", "retrain"],
                                              ["등록 전", "등록 후 (k=20)", "5종 재학습"])):
            x = i + (j - 1) * (w + 0.02)
            ax.bar(x, v, w, color=BAR[key], label=lab if i == 0 else None)
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks([0, 1], ["feat", "mlp"])
    ax.set(title="아는 표면 3종 macro-F1", ylim=(0, 1)); style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    fig.tight_layout(); fig.savefig(FIGS / "wbv_enroll.png", dpi=200); plt.close(fig)

    cols = ["known_acc", "known_f1", "new_flag", "known_flag", "auroc", "retrain_known_f1", "retrain_new_acc"]
    lines = ["# E. WBV(스마트폰 실험 대체) 결과", "",
             "참가자 하나 빼기 4-fold. 아는 표면 = tarmac, tiled_concrete, pavement_bricks / "
             "새 표면 = tiled_floor, carpet", "",
             "## (a) 아는 표면 분류 · (b) 새 표면 판별(τ 95%) · 5종 재학습 상한", "",
             base[cols].round(3).to_markdown(), "",
             "## (c) k개 등록 (gate 지표는 등록 성공한 경우만 평균)", "",
             k_df.set_index(["model", "gate", "k"]).round(3).to_markdown(), ""]
    (FIGS / "wbv_tables.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mlp,fcn,fcn-center")
    a = ap.parse_args()
    res = {(m, g): load(m, g) for m in a.models.split(",") for g in [False, True]}
    models = [m for m in a.models.split(",") if res[(m, False)] is not None]
    FIGS.mkdir(exist_ok=True)
    plot_k_curve(res, models)
    plot_old_f1(res, models)
    tables(res, models)
    plot_wbv()
    print("saved:", *sorted(p.name for p in FIGS.iterdir()))


if __name__ == "__main__":
    main()
