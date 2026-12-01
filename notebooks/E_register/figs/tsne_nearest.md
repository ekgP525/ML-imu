# (A) 공간에서 WBV 표면별 가장 가까운 공개 재질 prototype 비율

공개 8종 전체로 학습한 FeatureMLP 임베딩, 특성 ABC-mean, WBV 단위 변환(deg/s→rad/s, g→m/s²)

| WBV 표면        |   carpet |   soft_pvc |   soft_tiles |   concrete |   fine_concrete |   tiled |   hard_tiles |   wood |
|:----------------|---------:|-----------:|-------------:|-----------:|----------------:|--------:|-------------:|-------:|
| tarmac          |     0.01 |       0.02 |         0.01 |       0.01 |               0 |    0    |         0    |   0.96 |
| tiled_concrete  |     0.01 |       0.26 |         0.19 |       0.1  |               0 |    0.01 |         0.01 |   0.41 |
| pavement_bricks |     0    |       0.17 |         0.34 |       0.05 |               0 |    0.01 |         0.01 |   0.42 |
| tiled_floor     |     0.05 |       0.01 |         0    |       0    |               0 |    0    |         0    |   0.93 |
| carpet          |     0.01 |       0.01 |         0    |       0    |               0 |    0    |         0    |   0.98 |
