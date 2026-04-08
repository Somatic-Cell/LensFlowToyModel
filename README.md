# lens_flow_toy_v2_project + Optuna app

thin manifold を anchor にした **explicit-inverse flow** の toy 検証 v2 に、
**Optuna ベースのハイパーパラメータ探索アプリ**を追加した版です。

この版で増えたもの:

- `optuna_app.py`
  - `tune`: Optuna study を実行 / 再開
  - `export`: leaderboard, best trial, HTML plots を書き出し
- `requirements-optuna.txt`
  - Optuna / dashboard / plotly を含む依存

既存の `train_flow_toy_v2.py` はそのまま残してあります。
まず単発学習を回し、その後 Optuna で探索する流れを想定しています。

## 1. セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-optuna.txt
```

## 2. 単発で baseline を確認

```bash
python train_flow_toy_v2.py \
  --preset triplet \
  --sensor-y 0.0 \
  --sensor-shift 0.0 \
  --output-dir outputs/triplet_v2
```

## 3. Optuna で探索

### triplet を quick profile で回す

```bash
python optuna_app.py tune \
  --preset triplet \
  --sensor-y 0.0 \
  --sensor-shift 0.0 \
  --profile quick \
  --total-epochs 180 \
  --n-trials 30 \
  --study-name triplet-quick \
  --storage sqlite:///optuna_studies/triplet.db \
  --output-root optuna_trials/triplet \
  --device cuda \
  --keep-trial-artifacts
```

### patentEx3 を standard profile で回す

```bash
python optuna_app.py tune \
  --preset patentEx3 \
  --sensor-y 0.0 \
  --sensor-shift 0.5 \
  --profile standard \
  --total-epochs 260 \
  --n-trials 60 \
  --study-name patent-standard \
  --storage sqlite:///optuna_studies/patent.db \
  --output-root optuna_trials/patent \
  --device cuda \
  --keep-trial-artifacts
```

### 途中再開

同じ `--study-name` と `--storage` を指定してもう一度 `tune` を実行すると、既存 study を再利用して続きから回します。

## 4. Dashboard

```bash
optuna-dashboard sqlite:///optuna_studies/triplet.db
```

## 5. study の書き出し

```bash
python optuna_app.py export \
  --storage sqlite:///optuna_studies/triplet.db \
  --study-name triplet-quick \
  --output-dir optuna_trials/triplet/export
```

出力:

- `leaderboard.csv`
- `best_trial.json`
- `summary.md`
- `optimization_history.html` などの HTML plot（plotly が入っている場合）

## 6. Search profile

### quick

軽く当たりを見る用です。

- 小さめの探索空間
- trial 数を回しやすい
- まず失敗していない組を探す用途向き

### standard

通常はこちらがおすすめです。

- quick より広い探索
- patentEx3 のような harder case でも使いやすい

### wide

GPU 時間が十分あるとき向けです。

- レイヤ数 / hidden / 正則化強度を広く探索
- pruning を有効にして使う想定

## 7. objective の中身

各 trial は、`train_flow_toy_v2.py` の v2 loss をそのまま使いつつ、以下を探索します。

- `hidden`
- `layers`
- `lr`
- `lambda_geom`
- `lambda_q`
- `lambda_n`
- `lambda_range`
- `lambda_id`
- `lambda_warm`
- `warm_fraction`

best trial の score は

- `chamfer`
- `n_rmse`
- `q_w2`
- `curve_mse`

の重み付き和です。

## 8. trial artifact

`--keep-trial-artifacts` を付けると、各 trial ごとに

- `dense_overlay.png`
- `history.png`
- `metrics.json`
- `model.pt`

を保存します。

軽く回したい場合はこのフラグを外してください。
その場合でも `summary.txt` と `metrics.json` は残します。

## 9. どこを差し替えやすくしてあるか

### flow 本体

`src/flow_model.py`

ここだけ差し替えれば、Optuna 側はそのまま使えます。
必要な I/O は

- `forward(x, c) -> y, logdet`
- `inverse(y, c) -> x, logdet`

です。

### objective

`optuna_app.py` の `FlowToyObjective` にまとまっています。

- search space の変更
- score の変更
- pruning 条件の変更

はここだけ触れば済みます。

## 10. 注意

- いまの baseline flow は **simple affine coupling** です。
  hard case はまだ苦しいので、Optuna は「失敗していない領域探し」にかなり有効です。
- 本当に効きそうなら次は
  - rational-quadratic spline coupling
  - もう少し深い conditional flow
  - loss に OT 系の set matching を追加
  を試すのが自然です。
