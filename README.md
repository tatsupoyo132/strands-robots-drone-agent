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
既定モデルは `nova-lite`（`global.amazon.nova-2-lite-v1:0`）。モデルの選び方は下の「Agent 方式」を参照。

## 使い方

どのスクリプトもリポジトリのルートから、`.venv` の Python で実行する（例：`.venv/bin/python scripts/...`）。試験系は全試行成功で終了コード 0。

### 機体と制御器を確かめる（Bedrock なし）

```bash
# モデル検査（質量・慣性・actuator・地面・gear補正前後の推力→レンチ行列）
python scripts/inspect_model.py

# ミキサーの符号・軸確認（ホバー＋各軸トルクパルスの開ループ試験）
python scripts/check_signs.py

# Flight Controller 単体試験 = 固定ルール方式（離陸→目標地点→着陸 を同一条件で3回）
python scripts/test_controller.py --trials 3

# ミッション前の実測（長距離・範囲の端・複数経由点・高い位置。障害物なし）
python scripts/measure_prereq.py [--checks 2-1,2-2,2-3,3-1,3-2,4] [--viewer]
```

### ミッションの環境と、Agent が受け取るものを見る（Bedrock なし）

```bash
# 環境をビューアで見る（何も飛ばさない）
python scripts/show_environment.py --mission M3 [--variant a|b]
python scripts/show_environment.py --mission M4 [--level easy|hard] [--variant a|b] [--seed 1001]
python scripts/show_environment.py --mission M7 [--level easy|hard] [--openings full|window] [--seed 1001]

# Agent が受け取るもの（システムプロンプト・ツールの説明・指示文とミッション仕様）を表示
python scripts/show_agent_prompt.py --mission M3 [--no-map]
python scripts/show_agent_prompt.py --mission M4 [--level easy|hard]
python scripts/show_agent_prompt.py --mission M7
```

### ミッションを流す

1 回の実行が 1 つのバッチで、ログは `logs/<batch_id>/` に試行ごとに保存される。

```bash
# 固定ルール方式 Rule-R0（Bedrock なし）。M3・M4 の 6 条件、または 1 条件
python scripts/run_experiment.py --conditions all --method R0 --seeds 1001-1010
python scripts/run_experiment.py --mission M4 --level hard --variant b --method R0 --seeds 1001-1005

# Agent 方式（Bedrock を使う。--yes が無いと、試行の数とモデルを表示するだけで実行しない）
python scripts/run_experiment.py --mission M3 --variant b --method agent --model MODEL --seeds 1001 --yes

# M3 を、建物の地図（壁・屋根・開口部）を渡さずに流す（Agent だけ、design.md §3.3）
python scripts/run_experiment.py --mission M3 --variant b --no-map --method agent --model MODEL --seeds 1001 --yes

# M7 地図の無い迷路（Agent だけ、design.md §3.9）。1 条件、または 4 条件（easy / hard × full / window）
python scripts/run_experiment.py --mission M7 --level hard --openings window --method agent --model MODEL --seeds 1001 --yes
python scripts/run_experiment.py --conditions m7 --method agent --model MODEL --seeds 1001 --yes
```

| 条件 | 制限時間 | ツール呼び出しの上限 | 方式 |
|---|---|---|---|
| M3（-a・-b） | 260 s | 60 回 | R0・Agent |
| M3 nomap（-a・-b） | 260 s | 100 回 | Agent だけ |
| M4（easy・hard × -a・-b） | 180 s | 60 回 | R0・Agent |
| M7（easy・hard × full・window） | 400 s | 100 回 | Agent だけ |

制限時間と上限は実験の安全装置で、判断する側には伝えない。

`--model` には短い名前か、Bedrock のモデル ID（推論プロファイル ID）をそのまま渡す（`drone_agent.agent_method.MODELS`）。

| 名前 | Bedrock ID |
|---|---|
| `nova-lite`（既定） | `global.amazon.nova-2-lite-v1:0` |
| `claude-opus` / `claude-sonnet` / `claude-haiku` | `global.anthropic.claude-{opus,sonnet,haiku}-5-5` |
| ID を直接指定：Opus 4.5（本番） | `global.anthropic.claude-opus-4-5-20251101-v1:0` |
| ID を直接指定：Sonnet 4.6（予備実行） | `global.anthropic.claude-sonnet-4-6` |

- このアカウントでは Claude 5 系（Opus 5.5 など）は使えない（2026-12-05 に確認、AccessDeniedException）。本番は Opus 4.5 を ID で指定する。
- temperature は 0 を送る。ただし temperature を受け付けないモデル（Claude 5 系、Opus 4.7・4.8 など）には送らず、モデルの既定値で動かす（ログの `run_start` に記録）。
- 実行前に、使うモデル ID と temperature を表示する。
- 作業ツリーに未コミットの変更があると警告する。その試行は報告する結果から外す（design.md §7.1）。

ミッション（M3・M4・M7）の内容、条件、成功判定、設定値は [docs/design.md](docs/design.md) の §3（ミッション定義）・§7（比較実験計画）を参照。

### ログを集計・分析する（Bedrock なし）

```bash
# 集計表（logs/summary.csv・summary.md）。M3・M4 の R0 と Agent を同じ seed で比べる
python scripts/summarize.py [--seeds 1001-1005] [--batches BATCH1,BATCH2] [--include-dirty]

# 1 試行を上から見た図（経路・地図・止まった所）
python scripts/plot_trial.py logs/<batch_id>/<run_id>.jsonl [--out FILE.png]

# 1 試行を時間順に表示：Agent の発言、指示、結果、本当の位置、止まった所の近くの物
python scripts/show_timeline.py logs/<batch_id>/<run_id>.jsonl [--width 300]
```

### 飛行を録画する

`--record chase` または `--record chase+overview` を付けると、各試行の飛行を mp4 で保存する（ログと同じ場所に `<run_id>.mp4`）。

```bash
python scripts/run_experiment.py --mission M3 --variant b --method R0 --record chase+overview
```

- `chase`: 機体の後ろから、進む方向を向いたカメラ。機体とカメラの間に壁があると、壁の手前まで寄る（迷路の角や行き止まりでも機体が隠れない）。
- `chase+overview`: それに加えて、右下に飛行範囲全体を真上から見た小さな図（機体は赤、通った跡は黄）。
- 画面には条件・方式・モデル、シミュレーション時刻、実行中のコマンド、直前のコマンドの結果を重ねて表示する。
- 動画はシミュレーション時間で撮る。Agent が考えている間は映らず、コマンドからコマンドへ切り替わる。

### ビューアで確認する

`--viewer` を付けると MuJoCo のビューアを開き、実時間ペースで飛行を表示する（カメラは機体を追従）。
終了後は Enter でビューアを閉じる。

```bash
python scripts/test_controller.py --trials 1 --viewer
python scripts/run_experiment.py --mission M3 --variant b --method R0 --viewer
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
（検証・出力形式・ログが同一）。Agent に渡すのは次の3ツールだけ。

| ツール | 内容 |
|---|---|
| `get_drone_state()` | 位置・速度・姿勢（度）・角速度・接地有無・fault |
| `move_to(x, y, z, yaw_deg=None, hold_s=0)` | 目標へ移動して静定まで待つ（離陸もこれで行う）。移動しながら向きを変えられ（省略時は今の向き）、到達後に `hold_s` 秒留まる。時間制限は移動ごとに計算（2 × 見込み時間 ＋ 5 s） |
| `land()` | 現在の x, y で垂直降下し、接地後にモーター停止 |

- すべての結果に、機体のセンサーで見えた障害物の一覧（`map`）が付く。
- fault（`collision`・`control_error`・`out_of_bounds`）が起きるか、ミッションの制限時間を使い切ると、**ミッションは終了**し、以後のコマンドは `mission_ended` で断られる（`reset_simulation` は 2026-11-23 の決定で判断する側から外した）。

- ツール説明中の範囲・許容誤差は `FlightConfig` から生成する（実際の検証値と常に一致）。
- `SequentialToolExecutor` で 1 回に 1 ツールずつ実行。並行呼び出しは `FlightSession` 側でも拒否する。
- 1 試行あたりのツール呼び出し上限（M3・M4 では 60 回）に達すると打ち切る（実験の安全装置。判断する側には伝えない）。

## ログ

1 試行 = 1 ファイル `logs/<batch_id>/<run_id>.jsonl`（MVP のスクリプトは `logs/` 直下）。
バッチの設定は `logs/<batch_id>/batch.json`、録画した場合は動画が `<run_id>.mp4`。
レコードの種類と項目は [docs/design.md](docs/design.md) §6（ログスキーマ）を参照。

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

終了ステータス: `success` / `timeout` / `collision` / `control_error` / `out_of_bounds` / `rejected`。
`collision`・`control_error`・`out_of_bounds` の後は `reset()` するまで操作を拒否する。

| 安全制約 | 値 |
|---|---|
| 目標座標 | \|x\|,\|y\| ≤ 12.0 m、0.2 ≤ z ≤ 8.0 m（1 回の移動の距離に上限なし） |
| 中断条件 | \|x\|,\|y\| > 12.5 m、z > 9.0 m、傾き > 60°、地面以外との接触、0.5 m/s 超での接地 |
| 到達判定 | 位置誤差 < 0.1 m、速度 < 0.15 m/s、ヨー誤差 < 5° を 0.5 s 維持 |

## ディレクトリ

```
src/drone_agent/
  sim.py           Strands Robots でのロード、gear 補正、推力→レンチ行列
  mixer.py         [T, τ] → ローター推力（飽和優先度付き）
  state.py         DroneState（型付き状態）
  controller.py    カスケード制御器（位置P → 速度PI → SO(3)姿勢PD）
  policy.py        FlightControllerPolicy（制御器を Strands Robots Policy として包む）
  flight.py        FlightSession（run_policy で fly_to / land、異常検知、排他制御）
  sensors.py       機体のセンサー（障害物までの距離をレイで測る）
  mapping.py       センサーの結果から作る占有地図
  map_summary.py   占有地図 → 判断する側に渡す障害物の箱
  avoidance.py     移動中の障害物回避（進めないときは obstacle_stop）
  safety.py        障害物までの真の距離（回避が働いたかの確認用）
  geometry.py      複数のモジュールで使う幾何の関数
  environment.py   M3・M4 の構造物・障害物（シーンと仕様の共通データ）
  commands.py      DroneCommands（両方式共通の高レベルコマンド＋記録）
  tools.py         Strands Agent 用ツール
  agent_method.py  Agent 方式（モデルの選択、システムプロンプト、実行）
  recording.py     飛行の録画（mp4）
  mission.py       MVP の GoalMission（指示文・固定ルール手順・成否判定）
  harness.py       MVP の 1 試行の実行・評価・ログ
  logger.py        JSONL ロガー
  report.py        コンソール表示
  missions/
    spec.py          ミッション仕様（判断する側に渡す内容）
    m3_inspection.py M3 構造物の点検の判定
    m4_search.py     M4 捜索・偵察の判定
    evaluation.py    判定の共通部分
    monitor.py       飛行中のイベント（開口部の通過、確認完了など）の記録
    metrics.py       指標の計算と再計画の判定
    rule_r0.py       固定ルール方式 Rule-R0
    runner.py        1 試行の実行（条件・方式・ログ・録画）
scripts/
  inspect_model.py・check_signs.py・test_controller.py  モデル検査・符号確認・FC 単体試験
  measure_prereq.py    ミッション前の実測
  show_environment.py  ミッションの環境をビューアで見る
  show_agent_prompt.py Agent が受け取る内容を表示
  run_experiment.py    M3・M4・M7 の試行をまとめて実行
  summarize.py・plot_trial.py  集計表、1 試行の図
  show_timeline.py     1 試行の時間順の表示（Agent の発言・指示・結果）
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
- 地面はモデル上 10 m × 10 m の平面（`ground`, half-size 5 m）。MuJoCo の平面は衝突判定上は無限に広く、大きさは描画だけに効く。`FlightSession` は既定で 30 m × 30 m に描画する（`ground_half_size=15.0`、ビューアを開く前に設定）。
- Claude 5 系（`claude-opus` など）は、Bedrock の Marketplace で利用の同意をしていないと `AccessDeniedException` になる。同意していない場合は `global.anthropic.claude-sonnet-4-6` などを ID で指定する。
- 録画は 1 フレームあたり約 90 ms 余計にかかる（WSL2 の D3D12。影と反射は切っている）。
- `model.body_inertia` は主慣性軸系の値で、機体軸とは並びが異なる。機体座標系では
  Ixx=0.0367, Iyy=0.0254, Izz=0.0605, Ixz=−0.0021 kg·m²（`drone_agent.sim.body_inertia`）。
  Ixz により roll と yaw がわずかに連成する。
