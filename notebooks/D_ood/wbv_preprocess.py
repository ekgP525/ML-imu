"""전동 휠체어 WBV 데이터셋 전처리: 좌석 IMU → 표면별 구간 (N, 128, 6)

데이터: Mohamed, Dib, Sirlantzis. Measuring Whole-Body Vibrations on Powered Wheelchair Users:
        Introducing a Novel Dataset. Mendeley Data v2 (2024). DOI 10.17632/n7b9xxgw6v.2, CC BY 4.0

입력 (--src): Mendeley에서 받은 zip 그대로, 또는 푼 폴더. 안에서 VibrationData/User{1..4}/seat/ 를 찾는다
  - 폴더 이름 대소문자가 참가자마다 다르다 (Seat / seat)
  - User3 좌석은 data02.csv + data03.xlsx (openpyxl 필요)
  - 함께 든 VibrationData.rar, Back·Feet 센서는 쓰지 않는다

처리 순서 (정리 문서 WBV_데이터셋_전처리.md 5장)
  1. 참가자별 좌석 파일을 imu_time 순으로 이어 붙인다 → 참가자당 연속 녹화 1개
  2. imu_time 간격이 5ms보다 큰 곳(파일 경계)에서 조각(chunk)을 나눈다
  3. 채널 [gx, gy, gz, ax, ay, az] (Tampere 6채널과 같은 순서: 각속도 3 → 가속도 3)
  4. 참가자별 가속도 3축 평균을 빼서 중력 제거 (각속도는 그대로)
  5. 조각마다 200Hz → 100Hz (resample_poly, 구간으로 자르기 전에)
  6. readMe 시간으로 만든 표면 경계에서 앞뒤 margin초를 버린다
  7. 128스텝(1.28초)씩 겹치지 않게 자른다. 한 구간은 같은 표면·같은 주행·같은 조각 안에만 있다
  8. 멈춰 있던 구간 제거: 각속도 3축 표준편차 평균이 --still 미만인 구간 (기본 0.5, 0이면 끔)
     휠체어가 서 있던 구간은 어느 표면에서나 진동이 거의 없어 실내 표면처럼 보인다.
     az 진동 세기는 표면을 가르는 정보 자체라 기준으로 쓰지 않고 각속도로 판단한다
     (멈춘 구간은 길게 이어진 덩어리로 나오고 실내에 몰려 있음: tiled_floor 27%, carpet 12%, 실외 0~4%)
  정규화는 여기서 하지 않는다 → 실험 코드에서 학습 참가자만으로 통계를 낸다

출력 (--out, 기본 data/wbv/processed)
  X.npy (N, 128, 6) float32, y.npy (N,) int, recording.npy (N,) 참가자 0~3, pass_id.npy (N,),
  az_std.npy, gyro_std.npy (N,) 구간별 좌석 az 표준편차(g), 각속도 표준편차 평균(점검용), meta.json

실행
  python notebooks/D_ood/wbv_preprocess.py --src "~/Downloads/Measuring Whole-Body ... Dataset.zip"
  python notebooks/D_ood/wbv_preprocess.py --src data/wbv/raw --still 0     # 멈춘 구간도 남김
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
FS_RAW, FS = 200, 100
WIN = 128
CHANNELS = ["gx", "gy", "gz", "ax", "ay", "az"]
LABELS = ["tarmac", "tiled_concrete", "pavement_bricks", "tiled_floor", "carpet"]

# readMe.txt의 주행 시간(분:초)을 누적한 표면 경계 (초, 각 참가자 좌석 첫 행 기준)
# 진동 세기로 확인: 실외 → 실내 전환이 User1 1280s, User2 1390s, User3 1275s, User4 1170s 부근
SEGMENTS = {
    1: [(280, 436, "tarmac"), (436, 648, "tiled_concrete"), (648, 993, "pavement_bricks"),
        (993, 1215, "tiled_concrete"), (1271, 1492, "tiled_floor"), (1492, 1626, "carpet")],
    2: [(405, 604, "tarmac"), (604, 805, "tiled_concrete"), (805, 1141, "pavement_bricks"),
        (1141, 1378, "tiled_concrete"), (1378, 1554, "tiled_floor"), (1554, 1753, "carpet")],
    3: [(358, 520, "tarmac"), (520, 691, "tiled_concrete"), (691, 1031, "pavement_bricks"),
        (1031, 1271, "tiled_concrete"), (1271, 1423, "tiled_floor"), (1423, 1626, "carpet")],
    4: [(187, 311, "tarmac"), (311, 530, "tiled_concrete"), (530, 892, "pavement_bricks"),
        (892, 1169, "tiled_concrete"), (1232, 1349, "tiled_floor"), (1349, 1462, "carpet")],
}
# 참가자별 시간 기준 보정(초). 경계가 어긋나 보이면 여기만 바꾼다
OFFSET = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}


# ───────────────────────────── 파일 읽기 ─────────────────────────────
class Source:
    """zip 또는 폴더에서 VibrationData/User{n}/seat/ 파일을 찾아 읽는다."""

    def __init__(self, src):
        self.src = Path(src).expanduser()
        if self.src.suffix == ".zip":
            self.zf = zipfile.ZipFile(self.src)
            self.names = [n for n in self.zf.namelist() if not n.endswith("/")]
        else:
            self.zf = None
            self.names = [str(p.relative_to(self.src)) for p in self.src.rglob("*") if p.is_file()]

    def seat_files(self, user):
        out = []
        for n in self.names:
            parts = [p.lower() for p in Path(n).parts]
            if f"user{user}" in parts and "seat" in parts and Path(n).suffix.lower() in (".csv", ".xlsx"):
                out.append(n)
        if not out:
            raise FileNotFoundError(f"User{user}의 좌석 파일을 {self.src}에서 못 찾았어요")
        return sorted(out)

    def read(self, name):
        raw = self.zf.read(name) if self.zf else (self.src / name).read_bytes()
        if name.lower().endswith(".xlsx"):
            return pd.read_excel(io.BytesIO(raw), engine="openpyxl")
        return pd.read_csv(io.BytesIO(raw))


def load_user(source, user):
    """좌석 파일을 이어 붙여 (t초, 6채널 값, 조각 번호)를 돌려준다. t는 첫 행 기준."""
    files = source.seat_files(user)
    df = pd.concat([source.read(f) for f in files], ignore_index=True)
    df = df.sort_values("imu_time(ms)").reset_index(drop=True)
    ms = df["imu_time(ms)"].to_numpy(dtype=float)
    chunk = np.r_[0, np.cumsum(np.diff(ms) > 1000 / FS_RAW)]
    t = (ms - ms[0]) / 1000 + OFFSET[user]
    return t, df[CHANNELS].to_numpy(dtype=float), chunk, files


# ───────────────────────────── 구간 만들기 ─────────────────────────────
def make_windows(t, x, chunk, user, margin):
    """조각마다 100Hz로 줄인 뒤, 표면 경계 안에서 128스텝씩 자른다."""
    rows = []
    for c in np.unique(chunk):
        m = chunk == c
        xc = resample_poly(x[m], up=1, down=FS_RAW // FS, axis=0)
        tc = t[m][0] + np.arange(len(xc)) / FS
        for pass_id, (lo, hi, surface) in enumerate(SEGMENTS[user]):
            keep = np.where((tc >= lo + margin) & (tc < hi - margin))[0]
            for s in range(0, len(keep) - WIN + 1, WIN):
                idx = keep[s:s + WIN]
                if idx[-1] - idx[0] != WIN - 1:       # 조각 안에서 연속인지 (경계를 넘지 않음)
                    continue
                rows.append((xc[idx], surface, pass_id, int(c), float(tc[idx[0]])))
    return rows


def preprocess(src, margin=15.0, still=0.5):
    source = Source(src)
    X, y, rec, pas, az_std, gyro_std, info = [], [], [], [], [], [], []
    for r, user in enumerate(sorted(SEGMENTS)):
        t, x, chunk, files = load_user(source, user)
        x = x.copy()
        x[:, 3:] -= x[:, 3:].mean(axis=0)           # 중력 제거: 참가자별 가속도 평균
        n_before = 0
        for w, surface, pass_id, c, t0 in make_windows(t, x, chunk, user, margin):
            n_before += 1
            g = float(w[:, :3].std(axis=0).mean())
            if g < still:
                continue
            X.append(w); y.append(LABELS.index(surface)); rec.append(r); pas.append(pass_id)
            az_std.append(float(w[:, 5].std())); gyro_std.append(g)
        info.append({"user": user, "files": [Path(f).name for f in files], "rows": int(len(t)),
                     "seconds": round(float(t[-1] - t[0]), 1), "chunks": int(chunk.max() + 1),
                     "windows_before_still": n_before, "windows": int(np.sum(np.array(rec) == r))})
    out = {
        "X": np.stack(X).astype(np.float32), "y": np.array(y), "recording": np.array(rec),
        "pass_id": np.array(pas), "az_std": np.array(az_std, dtype=np.float32),
        "gyro_std": np.array(gyro_std, dtype=np.float32),
    }
    meta = {
        "labels": LABELS, "channels": CHANNELS, "fs_hz": FS, "window": WIN, "margin_s": margin,
        "still_gyro_std": still, "time_base": "첫 행 기준 (imu_time - 첫 imu_time)", "offset_s": OFFSET,
        "segments": {str(u): s for u, s in SEGMENTS.items()}, "users": info,
        "known": LABELS[:3], "new": LABELS[3:],
        "source": "Mohamed, Dib, Sirlantzis (2024) Mendeley Data v2, DOI 10.17632/n7b9xxgw6v.2, CC BY 4.0",
    }
    return out, meta


def save(out, meta, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        np.save(out_dir / f"{k}.npy", v)
    counts = pd.crosstab(pd.Series(out["y"]).map(dict(enumerate(LABELS))), out["recording"])
    meta["windows"] = {s: {f"user{u + 1}": int(counts.loc[s, u]) for u in counts.columns} for s in counts.index}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def load_processed(out_dir=ROOT / "data" / "wbv" / "processed"):
    """X, y, recording, pass_id, meta를 불러온다."""
    d = Path(out_dir)
    meta = json.loads((d / "meta.json").read_text())
    return (np.load(d / "X.npy"), np.load(d / "y.npy"), np.load(d / "recording.npy"),
            np.load(d / "pass_id.npy"), meta)


# ───────────────────────────── 점검 (정리 문서 9장) ─────────────────────────────
def check(out, meta):
    X, y, rec, pas = out["X"], out["y"], out["recording"], out["pass_id"]
    ok = lambda b, msg: print(("  [OK]   " if b else "  [확인] ") + msg)
    print("점검")
    for u in meta["users"]:
        ok(u["chunks"] == 2, f"User{u['user']}: {u['rows']:,}행, {u['seconds']}초, 조각 {u['chunks']}개, 파일 {u['files']}")
    ok(X.shape[1:] == (WIN, 6), f"X {X.shape}, y {y.shape}")
    acc_mean = X[:, :, 3:].mean(axis=(0, 1))
    ok(np.all(np.abs(acc_mean) < 0.02), f"가속도 평균 {np.round(acc_mean, 4)} (중력 제거 → 0 근처)")
    ok(set(np.unique(rec)) == {0, 1, 2, 3}, "참가자 4명 모두 있음")
    sd = pd.Series(out["az_std"]).groupby(pd.Series(y).map(dict(enumerate(LABELS)))).median()
    print("  표면별 구간 az 표준편차 중앙값(g):", {k: round(float(v), 4) for k, v in sd[LABELS].items()})
    ok(sd["tiled_floor"] < sd["tarmac"] and sd["carpet"] < sd["tarmac"],
       "실내 2종(tiled_floor, carpet)이 tarmac보다 조용함")
    print("  carpet vs tiled_floor:", "carpet이 더 조용" if sd["carpet"] < sd["tiled_floor"] else "carpet이 같거나 더 큼 (진동 세기로 구분 어려움)")
    for u in meta["users"]:
        print(f"  User{u['user']}: 멈춘 구간 제거 {u['windows_before_still'] - u['windows']}개 / {u['windows_before_still']}개")
    tab = pd.crosstab(pd.Series(y, name="surface").map(dict(enumerate(LABELS))), rec).loc[LABELS]
    tab.columns = [f"user{c + 1}" for c in tab.columns]
    tab["합계"] = tab.sum(axis=1)
    print("  표면 × 참가자 구간 수"); print(tab.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Mendeley zip 또는 푼 폴더")
    ap.add_argument("--out", default=str(ROOT / "data" / "wbv" / "processed"))
    ap.add_argument("--margin", type=float, default=15.0, help="표면 경계 앞뒤로 버릴 초")
    ap.add_argument("--still", type=float, default=0.5, help="각속도 표준편차 평균이 이 값 미만인 구간(멈춤) 제거, 0이면 끔")
    args = ap.parse_args()
    out, meta = preprocess(args.src, args.margin, args.still)
    save(out, meta, args.out)
    check(out, meta)
    print("저장:", args.out)
