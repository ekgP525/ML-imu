"""D. WBV(전동 휠체어) 미등록 판별: 참가자 하나 빼기 4-fold × 새 표면 조합.

- 분할: 참가자 하나를 테스트로 뺀다. 남은 3명 중 번호가 가장 큰 참가자를 τ용 검증 참가자로 둔다
- 임베딩 모델은 fold마다 여기서 직접 학습한다. 검증 참가자와 새 표면은 학습에 넣지 않는다
  (Tampere에서는 검증 녹화까지 학습에 들어가 τ가 빡빡해졌다 → 여기서는 처음부터 뺀다)
- 미등록 = 테스트 참가자의 새 표면 구간, 알려진 쪽 = 테스트 참가자의 아는 표면 구간
- 기본 구성은 새 표면 tiled_floor + carpet(실내). 5종 중 2종을 새 표면으로 두는 10가지 조합을 모두 돌린다
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path += [str(ROOT / "src"), str(ROOT / "notebooks" / "B_classic")]
from b_classic import FeatureMLP  # noqa: E402
from features import extract_features  # noqa: E402
from ood import EMBEDDING_SCORERS, SCALE_FREE_SCORERS, Prototype, auroc, run_masks  # noqa: E402
from wbv_preprocess import LABELS  # noqa: E402

SEED = 42
SCORERS = {**EMBEDDING_SCORERS, **SCALE_FREE_SCORERS}
TAU_METHODS = ("proto", "scaled", "scaled_nn", "cmaha", "ratio")
BASE_NEW = ("tiled_floor", "carpet")
NEW_COMBOS = list(combinations(LABELS, 2))


class FeatEmbed:
    """표준화한 특성 A~C를 그대로 임베딩으로, 로지스틱 회귀 점수를 logits로 쓴다."""

    def fit(self, F, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.scaler_ = StandardScaler().fit(F)
        self.lr_ = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(self.scaler_.transform(F), y)
        self.classes_ = self.lr_.classes_
        return self

    def embed(self, F):
        return self.scaler_.transform(F).astype(np.float32)

    def logits(self, F):
        return self.lr_.decision_function(self.scaler_.transform(F)).astype(np.float32)

    def predict(self, F):
        return self.lr_.predict(self.scaler_.transform(F))


MODELS = {"feat": FeatEmbed, "mlp": FeatureMLP}


def user_folds(rec):
    """참가자 하나 빼기. val은 남은 참가자 중 번호가 가장 큰 사람."""
    users = sorted(np.unique(rec))
    for u in users:
        train = [v for v in users if v != u]
        yield {"test": u, "train": train, "val": max(train), "fit": [v for v in train if v != max(train)]}


def run_wbv(F, y, rec, new=BASE_NEW, models=("feat", "mlp"), vib=None):
    """새 표면 조합 하나에 대해 4-fold × 모델별로 run_masks 결과와 진단 지표를 모은다."""
    F = np.asarray(F, dtype=float)
    new_idx = [LABELS.index(s) for s in new]
    is_new = np.isin(y, new_idx)
    rows = []
    for f in user_folds(rec):
        known = ~is_new
        train = np.isin(rec, f["train"]) & known
        fit = np.isin(rec, f["fit"]) & known
        val = (rec == f["val"]) & known
        test_known = (rec == f["test"]) & known
        test_new = (rec == f["test"]) & is_new
        for name in models:
            m = MODELS[name]().fit(F[fit], y[fit])
            z, logits = m.embed(F), m.logits(F)
            pred = np.asarray(m.predict(F[test_known])).astype(int)
            proto = Prototype().fit(z[train], y[train])
            d = {g: proto.score(z[mask]) for g, mask in [("train", train), ("known", test_known), ("new", test_new)]}

            def pair(a, b):
                return auroc(np.r_[np.zeros(len(d[a])), np.ones(len(d[b]))], np.r_[d[a], d[b]])

            diag = {"known_acc": float(np.mean(pred == y[test_known])),
                    "auroc_train_known": pair("train", "known"), "auroc_train_new": pair("train", "new")}
            for r in run_masks(z, y, train, fit, val, test_known, test_new, logits=logits,
                               scorers=SCORERS, tau_methods=TAU_METHODS, vib=vib):
                rows.append({"model": name, "new": "+".join(new), "test_user": int(f["test"]) + 1,
                             "val_user": int(f["val"]) + 1, **r, **diag})
    return rows


def run_all(X, y, rec, combos=NEW_COMBOS, models=("feat", "mlp")):
    """10가지 새 표면 조합 전부. 진동 세기 = 가속도 Z(채널 5) 표준편차."""
    F = extract_features(X, "ABC")
    vib = X[:, :, 5].std(axis=1)
    rows = []
    for new in combos:
        rows += run_wbv(F, y, rec, new=new, models=models, vib=vib)
    df = pd.DataFrame(rows)
    df["base"] = df["new"] == "+".join(BASE_NEW)
    return df
