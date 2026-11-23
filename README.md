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

Agent 方式の実行には Amazon Bedrock を利用できる AWS 認証情報が必要
（`~/.aws` の設定、または `AWS_PROFILE` / `AWS_REGION` 環境変数）。
既定モデルは `global.amazon.nova-2-lite-v1:0`。

## 使い方

```bash
# モデル検査（質量・慣性・actuator・地面・gear補正前後の推力→レンチ行列）
python scripts/inspect_model.py

# ミキサーの符号・軸確認（ホバー＋各軸トルクパルスの開ループ試験）
python scripts/check_signs.py

# Flight Controller 単体試験 = 固定ルール方式（離陸→目標地点→着陸 を同一条件で3回）
python scripts/test_controller.py --trials 3

# 障害物回避の単体試験（柱・壁・2本柱のスラローム・回り込めない壁。経路の上面図 SVG を logs/ に出力）
python scripts/test_avoidance.py [--scenario pillar wall slalom blocked] [--no-avoidance] [--viewer]

# Strands Agent 経由のミッション（同じミッション・同じツールを Agent が判断して実行）
python scripts/run_agent_mission.py --trials 3 [--model MODEL_ID] [--max-calls 20]
```

どのスクリプトもリポジトリのルートから実行する。試験系は全試行成功で終了コード 0。

### ビューアで確認する

`--viewer` を付けると MuJoCo のビューアを開き、実時間ペースで飛行を表示する（カメラは機体を追従）。
終了後は Enter でビューアを閉じる。

```bash
python scripts/test_controller.py --trials 1 --viewer
python scripts/run_agent_mission.py --trials 1 --viewer   # Bedrock を呼ぶので注意
```

- ディスプレイが必要（WSL2 では WSLg）。表示がない環境では `open_viewer failed` で終了する。
- 物理計算の結果は `--viewer` の有無で変わらない（実時間に合わせて待つだけ）。
- Agent 方式では、Agent の推論中は物理時間が止まるため、機体は空中で静止して見える。

### MVP ミッション（`drone_agent.mission.GoalMission`）

地上 (0, 0) から真上に高度 1.0 m へ離陸 → 目標 (2.0, 1.0, 1.5) へ移動 → その場で着陸。
成功判定はツール履歴と最終状態のみで行い、Agent の自己申告は使わない。

| 判定項目 | 条件 |
|---|---|
| 異常なし | `collision` / `control_error` / `out_of_bounds` が一度もない |
| 離陸 | 最初に成功した `move_to` が (0, 0, 1.0) の 0.1 m 以内 |
| 目標到達 | 成功した `move_to` のいずれかが目標の 0.1 m 以内 |
| 着陸 | 最後の飛行コマンドが `land` で success、着陸位置が目標 xy の 0.15 m 以内 |
| 時間 | 飛行コマンドのシミュレーション時間合計 ≤ 60 s |

## Agent ツール

Agent 方式と固定ルール方式は、同じ `drone_agent.commands.DroneCommands` を経由する
（検証・出力形式・ログが同一）。Agent に渡すのは次の4ツールだけ。

| ツール | 内容 |
|---|---|
| `get_drone_state()` | 位置・速度・姿勢（度）・角速度・接地有無・fault |
| `move_to(x, y, z, yaw_deg=0)` | 目標へ移動して静定まで待つ（離陸もこれで行う） |
| `land()` | 現在の x, y で垂直降下し、接地後にモーター停止 |
| `reset_simulation()` | ミッション開始位置の地上へ戻し fault を解除 |

- ツール説明中の範囲・許容誤差は `FlightConfig` から生成する（実際の検証値と常に一致）。
- `SequentialToolExecutor` で 1 回に 1 ツールずつ実行。並行呼び出しは `FlightSession` 側でも拒否する。
- 1 試行あたりのツール呼び出し上限（既定 20）に達すると `agent.cancel()` でループを止める。

## ログ

1 試行 = 1 ファイル `logs/<UTC時刻>_<rule|agent>_<id>.jsonl`。

| type | 内容 |
|---|---|
| `run_start` | モード、ミッション、初期状態、FlightConfig/制御ゲイン、制御周期、git commit（dirty 含む）、各パッケージのバージョン、seed（現状は決定的なため null）、Agent 方式ではモデル ID・システムプロンプト・指示文 |
| `tool_call` | 呼び出し順、ツール名、入力、出力（Agent に返した観測そのもの）、シミュレーション時刻、実時間 |
| `state` | 25 Hz で間引いた位置・速度・姿勢・角速度・目標・推力/トルク指令・各ローター推力・飽和フラグ |
| `agent` | 最終応答、stop_reason、トークン使用量、全メッセージ（Agent 方式のみ） |
| `error` | 試行中の例外とトレースバック（試行は失敗扱いで次へ進む） |
| `run_end` | 成否、終了理由（`mission complete` / 異常種別 / 未達項目）、判定項目、指標 |

## Flight Controller

Flight Controller は Strands Robots の **Policy**（`drone_agent.policy.FlightControllerPolicy`）として実装し、
`robot.run_policy()`（PolicyRunner）で実行する。全ローター指令が Strands Robots の
`get_observation → policy.get_actions → send_action` 経路を通る。

```
Agent ─ move_to ─▶ FlightSession.fly_to
                      └─ robot.run_policy(policy_object=FlightControllerPolicy,
                                          control_frequency=250, control_substeps=2,
                                          action_horizon=1, fast_mode=True,
                                          n_steps=タイムアウト分, stop_when=supervise)
                            └─ 毎ステップ: get_actions(観測) → 4ローター推力 → send_action
                               supervise(): 異常検知・到達判定・ログ → True で終了
```

- 目標値は自然言語の instruction ではなく `FlightSession` が Policy に直接渡す（`reads_instruction=False`）。
- `fast_mode=True`（実時間に同期しない）で、物理時間はコマンド実行中にしか進まない。Agent の推論待ちは制御ループに入らない。
- 観測 `base_lin_vel` はワールド系、`base_ang_vel` は機体系（free joint の qvel と同じ）であることを実測で確認済み。
- 接地判定は観測に含まれないため、Policy にはセッションから接触判定関数を渡している。

| 段 | 内容 |
|---|---|
| 位置 P | 目標位置 → 速度目標（水平 1.0 m/s、上昇 0.8 m/s、下降 0.5 m/s で制限） |
| 速度 PI | 速度誤差 → 加速度指令（傾き 25° 以内、接地中・飽和中は積分停止） |
| 姿勢目標 | 加速度＋ヨー → 目標姿勢 R_d と合計推力 T |
| 姿勢 PD | SO(3) 幾何学的制御（Lee et al. 2010）、慣性テンソルでゲインをスケール |
| ミキサー | [T, τ] → 4ローター推力（roll/pitch > 推力 > yaw の優先度で飽和処理） |

ヨー目標は 45°/s でスルーさせる（180° の姿勢誤差で SO(3) 誤差が 0 になる特異点を避けるため）。

終了ステータス: `success` / `timeout` / `obstacle_stop` / `collision` / `control_error` / `out_of_bounds` / `rejected`。
`collision`・`control_error`・`out_of_bounds` の後は `reset()` するまで操作を拒否する（`obstacle_stop` は fault ではない）。

### 障害物回避（`drone_agent.avoidance`、`drone_agent.sensor`）

`move_to`（`fly_to`）の実行中は、位置 P と速度 PI の間に反応的な回避層が入り、
直線の速度目標を障害物の周りで滑らかに曲げる。`land` では使わない。

```
v_nom  = 位置P（目標へ直線）
v_guid = 障害物の近くで v_nom の向きを接線方向へ曲げる（回り込み）
v_cmd  = v_nom + ローパス(v_guid − v_nom)        … 急な方向転換をしない
       → 安全制約へ射影: 各障害物方向 u について v·u ≤ γ (d − d_safe)
```

| 項目 | 内容 | 既定値（`AvoidanceConfig`） |
|---|---|---|
| センサー | `mj_multiRay` で機体重心から放射状にレイを飛ばす（水平 2° 刻み × 仰角 −20/0/+20°、上下半球）。機体自身と地面は除く。最大 20 m | 50 Hz（間は自機の移動分で距離を補正） |
| 回り込み | 影響範囲内の障害物に、距離に比例する重み w を付け、目標方向を障害物の接線方向へ曲げる。回る側は 1 回の接近ごとに決めて保持（目標寄りの側、同点なら空いている側） | 影響範囲 2.5 m、接線ゲイン 2.0、反発ゲイン 0.6 |
| 安全層 | 障害物へ近づく速度を γ(d − d_safe) 以下に制限（CBF 型）。壁に沿った移動は妨げない。飛行範囲（±4.25 m、z 0.1〜3.75 m）も仮想の壁として扱う | d_safe 0.75 m、γ 1.2 /s |
| 停止 | 障害物の近くで目標へ 0.1 m 以上近づけない状態が 4 s 続いたら、`obstacle_stop` を返してホバリング（fault ではない） | — |

- 結果の JSON には `obstacle`（コマンド中にセンサーが捉えた最も近い障害物の距離・方位・名前）が付く。
- 障害物が無い場所では v_cmd = v_nom で、回避なしと同じ動きになる（MVP ミッションの結果は変更前と一致）。
- 局所的な回避なので、袋小路や長い壁の向こうの目標には届かない。その場合は `obstacle_stop` を受けて、
  判断する側（Agent / 固定ルール）が経由点を選び直す。
- 回避を切る場合は `FlightConfig(avoidance=AvoidanceConfig(enabled=False))`。
- 障害物は `FlightSession(obstacles=[Obstacle(...)])` で追加する（`add_object` 後に gear 補正をかけ直す）。

`scripts/test_avoidance.py` の結果（離陸後 (−3, 0) から (3, y, z) へ `move_to` 1 回）:

| シナリオ | 結果 | 経路長（直線） | 最小離隔（真値） | 最大傾き |
|---|---|---|---|---|
| pillar（直径 0.6 m の柱が直線上） | success | 6.99 m（6.00 m） | 1.11 m | 14.4° |
| wall（幅 2 m の壁が直線上） | success | 7.85 m（6.00 m） | 0.81 m | 14.4° |
| slalom（左右にずれた柱 2 本） | success | 7.55 m（6.02 m） | 0.91 m | 9.8° |
| blocked（飛行範囲を横切る壁） | obstacle_stop | — | 0.84 m | 14.4° |

回避を切ると（`--no-avoidance`）4 シナリオとも `collision` になる。

| 安全制約 | 値 |
|---|---|
| 目標座標 | \|x\|,\|y\| ≤ 4.0 m、0.2 ≤ z ≤ 3.5 m、1回の移動 ≤ 8.0 m |
| 中断条件 | \|x\|,\|y\| > 4.5 m、z > 4.0 m、傾き > 60°、地面以外との接触、0.5 m/s 超での接地 |
| 到達判定 | 位置誤差 < 0.1 m、速度 < 0.15 m/s、ヨー誤差 < 5° を 0.5 s 維持 |

## ディレクトリ

```
src/drone_agent/
  sim.py         Strands Robots でのロード、gear 補正、推力→レンチ行列
  mixer.py       [T, τ] → ローター推力（飽和優先度付き）
  state.py       DroneState（型付き状態）
  controller.py  カスケード制御器（位置P → 速度PI → SO(3)姿勢PD）
  sensor.py      レイキャスト障害物センサー（方向ごとの距離）
  avoidance.py   反応的な障害物回避（速度目標を滑らかに曲げる＋安全制約）
  policy.py      FlightControllerPolicy（制御器を Strands Robots Policy として包む）
  flight.py      FlightSession（run_policy で fly_to / land、異常検知、排他制御）
  commands.py    DroneCommands（両方式共通の高レベルコマンド＋記録）
  tools.py       Strands Agent 用ツール
  mission.py     GoalMission（指示文・固定ルール手順・成否判定）
  harness.py     1 試行の実行・評価・ログ
  logger.py      JSONL ロガー
  report.py      コンソール表示
scripts/         モデル検査・符号確認・FC単体試験・Agentミッション
logs/            実行ログ（JSONL、git管理外）
docs/            設計・検証メモ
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
