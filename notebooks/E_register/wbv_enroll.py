"""E. WBV(전동 휠체어) 데이터로 스마트폰 실험 대체: 아는 표면 분류 · 새 표면 판별 · k개 등록

팀 폰 녹화(아는 바닥 3종 + 새 바닥 2종 × 장소 3곳) 대신 D가 전처리한 WBV 데이터를 쓴다.
  아는 표면 = tarmac, tiled_concrete, pavement_bricks / 새 표면 = tiled_floor, carpet (D 기본 구성)
  "장소" 역할 = 참가자 4명. 분할과 모델 학습은 D(wbv_ood.py)와 같다.

fold (테스트 참가자 u 하나 빼기)
  train = 나머지 3명, val = 그중 번호가 가장 큰 참가자, fit = train − val
  임베딩 모델(feat: 표준화 특성 / mlp: B의 FeatureMLP)은 fit 참가자의 아는 표면으로만 학습
  prototype = train 참가자의 아는 표면 평균, τ = fit prototype 기준 val 구간의 95% 거리

평가 (테스트 참가자 u)
  (a) known_acc / known_f1   : 아는 표면 구간을 prototype으로 분류 (다른 사람 = 도메인 차이)
  (b) new_flag / known_flag  : d(z) > τ 로 미등록 판정된 비율 (새 표면 / 아는 표면), auroc
  (c) k개 등록               : 등록 참가자 e(train 중 하나)의 새 표면 구간에서 시간 순으로 k개 → μ_new 추가
                               new_acc     = u의 새 표면 구간이 그 표면으로 분류되는 비율
                               known_f1_after = 등록 후 u의 아는 표면 macro-F1 (3종 기준)
                               --gate      = τ를 넘은 구간만 쌓음 (k개 안 모이면 등록 실패)
      retrain (상한)         : 5종 전체로 학습한 모델 + 5종 prototype

실행 (레포 루트, Windows는 PYTHONUTF8=1 필요: D의 load_processed가 meta.json을 기본 인코딩으로 읽음)
  python notebooks/E_register/wbv_enroll.py
  python notebooks/E_register/wbv_enroll.py --log
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path += [str(ROOT / "src"), str(ROOT / "notebooks" / "B_classic"), str(ROOT / "notebooks" / "D_ood")]
from features import extract_features  # noqa: E402
from wbv_ood import MODELS, user_folds  # noqa: E402
from wbv_preprocess import LABELS, load_processed  # noqa: E402

SEED = 42
KS = [1, 5, 10, 20]
TPR = 0.95
KNOWN = ["tarmac", "tiled_concrete", "pavement_bricks"]
NEW = ["tiled_floor", "carpet"]


def protos(z, y):
    cl = np.unique(y)
    return cl, np.stack([z[y == c].mean(0) for c in cl])


def nearest(z, cl, P):
    D = np.linalg.norm(z[:, None, :] - P[None], axis=2)
    return cl[D.argmin(1)], D.min(1)


def run(X, y_idx, rec, models=("feat", "mlp"), n_repeats=10):
    F = extract_features(X, "ABC").to_numpy(float)
    y = np.array(LABELS)[y_idx]
    is_new = np.isin(y, NEW)
    base, rows = [], []
    for f in user_folds(rec):
        tr, fit = np.isin(rec, f["train"]), np.isin(rec, f["fit"])
        val, te = rec == f["val"], rec == f["test"]
        te_k, te_n = te & ~is_new, te & is_new
        for name in models:
            m = MODELS[name]().fit(F[fit & ~is_new], y[fit & ~is_new])
            z = m.embed(F)
            cl, P = protos(z[tr & ~is_new], y[tr & ~is_new])
            cl_f, P_f = protos(z[fit & ~is_new], y[fit & ~is_new])
            tau = float(np.quantile(nearest(z[val & ~is_new], cl_f, P_f)[1], TPR))

            pk, dk = nearest(z[te_k], cl, P)
            dn = nearest(z[te_n], cl, P)[1]
            # 전체 재학습(상한): 5종으로 학습
            m5 = MODELS[name]().fit(F[fit], y[fit])
            z5 = m5.embed(F)
            cl5, P5 = protos(z5[tr], y[tr])
            p5k, p5n = nearest(z5[te_k], cl5, P5)[0], nearest(z5[te_n], cl5, P5)[0]
            known_f1 = f1_score(y[te_k], pk, labels=KNOWN, average="macro")
            base.append(dict(
                model=name, test_user=int(f["test"]) + 1, tau=tau,
                known_acc=float((pk == y[te_k]).mean()), known_f1=known_f1,
                new_flag=float((dn > tau).mean()), known_flag=float((dk > tau).mean()),
                auroc=roc_auc_score(np.r_[np.zeros(len(dk)), np.ones(len(dn))], np.r_[dk, dn]),
                retrain_known_f1=f1_score(y[te_k], p5k, labels=KNOWN, average="macro"),
                retrain_new_acc=float((p5n == y[te_n]).mean()),
                **{f"retrain_new_acc_{s}": float((p5n[y[te_n] == s] == s).mean()) for s in NEW}))

            for gate in (False, True):
                for e in f["train"]:
                    for k in KS:
                        for r in range(n_repeats):
                            rng = np.random.default_rng([SEED, int(f["test"]), int(e), k, r, int(gate)])
                            mus, ok = [], True
                            for s in NEW:
                                sup = np.where((rec == e) & (y == s))[0]          # 시간 순
                                start = int(rng.integers(0, max(1, len(sup) - k + 1)))
                                seq = sup[start:]
                                if gate:
                                    seq = seq[nearest(z[seq], cl, P)[1] > tau]
                                if len(seq) < k:
                                    ok = False
                                    break
                                mus.append(z[seq[:k]].mean(0))
                            row = dict(model=name, gate=gate, test_user=int(f["test"]) + 1,
                                       enroll_user=int(e) + 1, k=k, repeat=r, enroll_success=float(ok))
                            if ok:
                                cl2, P2 = np.r_[cl, NEW], np.vstack([P, mus])
                                pk2 = nearest(z[te_k], cl2, P2)[0]
                                pn2 = nearest(z[te_n], cl2, P2)[0]
                                yt, yp = np.r_[y[te_k], y[te_n]], np.r_[pk2, pn2]
                                row.update(
                                    new_acc=float((pn2 == y[te_n]).mean()),
                                    **{f"new_acc_{s}": float((pn2[y[te_n] == s] == s).mean()) for s in NEW},
                                    known_f1_before=known_f1,
                                    known_f1_after=f1_score(y[te_k], pk2, labels=KNOWN, average="macro"),
                                    known_to_new=float(np.isin(pk2, NEW).mean()),
                                    all_macro_f1=f1_score(yt, yp, labels=LABELS, average="macro"),
                                    all_acc=float((yt == yp).mean()))
                            rows.append(row)
    return pd.DataFrame(base), pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="feat,mlp")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "notebooks" / "E_register" / "out"))
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args()

    X, y, rec, _, _ = load_processed()
    base, df = run(X, y, rec, models=tuple(a.models.split(",")), n_repeats=a.repeats)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    base.to_csv(out / "wbv_base.csv", index=False)
    df.to_csv(out / "wbv_enroll_raw.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    b = base.drop(columns="test_user").groupby("model").mean()
    print("\n[(a) 아는 표면 분류 · (b) 새 표면 판별 · 재학습 상한 — 테스트 참가자 4명 평균]")
    print(b.round(3))
    metrics = ["enroll_success", "new_acc", "new_acc_tiled_floor", "new_acc_carpet", "known_f1_before",
               "known_f1_after", "known_to_new", "all_macro_f1", "all_acc"]
    by_k = df.groupby(["model", "gate", "k"])[metrics].mean()
    print("\n[(c) k개 등록 — 테스트 참가자 × 등록 참가자 × 반복 평균]")
    print(by_k.round(3))
    by_k.to_csv(out / "wbv_enroll_by_k.csv")

    if a.log:
        from evaluate import log_result
        for name, r in b.iterrows():
            log_result("E", f"wbv-{name}", {"macro_f1": r.known_f1, "accuracy": r.known_acc, "auroc": r.auroc},
                       setting="wbv_known3_proto", fold="mean",
                       note=f"WBV 폰 대체, 참가자 하나 빼기 4-fold. 아는 3종 prototype 분류, "
                            f"τ(95%) 새 표면 판정 {r.new_flag:.3f} / 아는 표면 오판정 {r.known_flag:.3f}, "
                            f"5종 재학습 known_f1 {r.retrain_known_f1:.3f} new_acc {r.retrain_new_acc:.3f}")
        for (name, gate, k), r in by_k.reset_index().set_index(["model", "gate", "k"]).iterrows():
            log_result("E", f"wbv-{name}", {"macro_f1": r.all_macro_f1, "accuracy": r.all_acc},
                       setting=f"wbv_enroll_k{k}{'_gate' if gate else ''}", fold="mean",
                       note=f"new_acc {r.new_acc:.3f} (tiled_floor {r.new_acc_tiled_floor:.3f}, "
                            f"carpet {r.new_acc_carpet:.3f}), known_f1 {r.known_f1_before:.3f}→"
                            f"{r.known_f1_after:.3f}, 등록 성공 {r.enroll_success:.3f}")


if __name__ == "__main__":
    main()
