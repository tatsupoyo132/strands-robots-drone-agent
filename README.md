# strands-drone-agent

Strands Robots × MuJoCo で、シミュレーション上のドローン（Skydio X2）を
Strands Agent に高レベルツール経由で操縦させる検証用リポジトリ。
AI Builders Day 2026 登壇用。

## 構成方針

- **Agent**: 状態確認・目標地点の選択・再計画（高レベルツールのみ使用）
- **Flight Controller**: 固定周期の位置・姿勢制御とミキサー（決定的）
- **MuJoCo**: 物理シミュレーション・衝突判定

Agent は物理 step や actuator 値を直接操作しない。

## 動作環境

| 項目 | バージョン |
|---|---|
| Python | 3.12.13 |
| strands-agents | 1.63.0 |
| strands-robots[sim-mujoco] | 0.5.3 |
| mujoco | 3.17.0 |

全依存は `requirements.txt`（`uv pip compile requirements.in` で生成）で固定。

## セットアップ

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 使い方

```bash
# モデル検査（質量・慣性・actuator・地面・gear補正前後の推力→レンチ行列）
python scripts/inspect_model.py

# ミキサーの符号・軸確認（ホバー＋各軸トルクパルスの開ループ試験）
python scripts/check_signs.py

# Flight Controller 単体試験（離陸→目標地点→着陸 を同一条件で3回）
python scripts/test_controller.py --trials 3
```

## Flight Controller

`drone_agent.flight.FlightSession` がシミュレーションと制御器を保持し、`fly_to` / `land` の
各コマンド内で固定周期（250 Hz = 0.002 s × 2 substep）の制御ループを完了まで回す。
物理時間はコマンド実行中にしか進まないため、Agent の推論待ちは制御ループに入らない。

| 段 | 内容 |
|---|---|
| 位置 P | 目標位置 → 速度目標（水平 1.0 m/s、上昇 0.8 m/s、下降 0.5 m/s で制限） |
| 速度 PI | 速度誤差 → 加速度指令（傾き 25° 以内、接地中・飽和中は積分停止） |
| 姿勢目標 | 加速度＋ヨー → 目標姿勢 R_d と合計推力 T |
| 姿勢 PD | SO(3) 幾何学的制御（Lee et al. 2010）、慣性テンソルでゲインをスケール |
| ミキサー | [T, τ] → 4ローター推力（roll/pitch > 推力 > yaw の優先度で飽和処理） |

ヨー目標は 45°/s でスルーさせる（180° の姿勢誤差で SO(3) 誤差が 0 になる特異点を避けるため）。

終了ステータス: `success` / `timeout` / `collision` / `control_error` / `out_of_bounds` / `rejected`。
`collision`・`control_error`・`out_of_bounds` の後は `reset()` するまで操作を拒否する。

| 安全制約 | 値 |
|---|---|
| 目標座標 | \|x\|,\|y\| ≤ 4.0 m、0.2 ≤ z ≤ 3.5 m、1回の移動 ≤ 8.0 m |
| 中断条件 | \|x\|,\|y\| > 4.5 m、z > 4.0 m、傾き > 60°、地面以外との接触、0.5 m/s 超での接地 |
| 到達判定 | 位置誤差 < 0.1 m、速度 < 0.15 m/s、ヨー誤差 < 5° を 0.5 s 維持 |

## ディレクトリ

```
src/drone_agent/   シミュレーション・ミキサー・Flight Controller・Agentツール
scripts/           モデル検査・FC単体試験・Agentミッション実行
logs/              実行ログ（JSONL、git管理外）
docs/              設計・検証メモ
```

## 既知の制約

- Skydio X2（MuJoCo Menagerie 版 `x2.xml`）は、ヨー反トルクの gear 符号が roll と同じパターン
  （左右で符号が分かれる）になっており、推力→[T, τx, τy, τz] の変換行列が rank 3 で
  ヨーを独立に制御できない。本リポジトリでは実行時に gear のヨー成分を対角パターン
  （thrust1〜4 = −, +, −, +）へ補正して使用する（`drone_agent.sim.fix_yaw_gear`）。補正後は rank 4。
- Strands Robots 経由でロードすると timestep は 0.002 s（x2.xml の 0.01 s ではない）。
- `Robot(..., keyframe="hover")` は初期状態に反映されない（qpos z=0.1, ctrl=0 のまま）。
- 地面は 10 m × 10 m の平面（`ground`, half-size 5 m）。
- `model.body_inertia` は主慣性軸系の値で、機体軸とは並びが異なる。機体座標系では
  Ixx=0.0367, Iyy=0.0254, Izz=0.0605, Ixz=−0.0021 kg·m²（`drone_agent.sim.body_inertia`）。
  Ixz により roll と yaw がわずかに連成する。
