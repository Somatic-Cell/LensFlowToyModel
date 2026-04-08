# v2 toy notes

## What changed from v1

- minibatch 学習をやめ、fixed-context full-batch に変更
- objective を `exact_nll + n_penalty` から
  - set matching (Chamfer)
  - latent quantile matching
  - off-manifold penalty
  - range penalty
  - weak warm-start
  へ変更
- 可視化を `n_alpha_eval=4001` の dense overlay に変更

## Result summary

### triplet

- `dense_overlay.png` では learned curve が real target にかなり近い
- まだ中央付近の曲率差は残る
- fixed-context sanity check としては **通った寄り**

### patentEx3 (sensorShift=0.5)

- low-level metrics (`chamfer`, `n_rmse`) はかなり小さくなる
- しかし dense overlay を見ると learned curve はまだ実 target の S-shape / hook を再現できていない
- したがって hard case については **まだ失敗** と判断すべき

## Interpretation

v2 の改善で

- v1 の「latent collapse / coverage failure」は多少ましになった
- easy case では成立性が見える

一方で

- hard case では **simple affine-coupling RealNVP baseline が弱い**
- あるいは objective がまだ不足している

という切り分けになった。

## Practical next step

この baseline の次は

1. spline coupling などの richer flow に差し替える
2. target manifold の ordered-curve loss をもう少し丁寧に入れる
3. fixed-context で hard case が通ってから multi-context に進む

の順が自然。
