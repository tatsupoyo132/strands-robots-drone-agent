# 検証設計書（02 企画・検証設計）

AI Builders Day 2026 登壇に向けた検証の設計。MVP（`b2db41a` 時点）の実測値と制約を前提とし、
03 ミッション・評価機能と 04 実験・結果分析が、この文書だけで実装・実行に着手できることを目的とする。

- 実測環境: Python 3.12.13 / strands-agents 1.63.0 / strands-robots[sim-mujoco] 0.5.3 / mujoco 3.17.0（`requirements.txt` 固定）
- 実測日: 2026-11-22（ルール方式とモデル検査は本書作成時に再実行、Agent 方式は §1.5 参照）
- 数値の変更は §8 の変更履歴に理由とともに記録する

---

## 1. MVP 結果の棚卸し

### 1.1 モデル（Skydio X2 / MuJoCo Menagerie `x2.xml`、Strands Robots 経由でロード）

| 項目 | 実測値 |
|---|---|
| ロード方法 | `strands_robots.Robot(name="skydio_x2", mode="sim")`（`drone_agent.sim.create_sim`） |
| 自由度 | free joint 1 個（nq=7, nv=6）、nu=4、nsensor=3 |
| timestep | 0.002 s（x2.xml の 0.01 s ではない） |
| 質量 | 1.325 kg、ホバー推力 12.998 N（1 ローター 3.250 N）、推力重量比 4.0 |
| 慣性（機体系） | Ixx=0.0367, Iyy=0.0254, Izz=0.0605, Ixz=−0.0021 kg·m² |
| actuator | `skydio_x2/thrust1..4`、入力 = 各ローター推力 [N]、ctrlrange [0, 13] |
| gear 補正 | ヨー成分を (−, +, −, +)×0.0201 に補正（元は rank 3 → 補正後 rank 4, cond 49.8） |
| 衝突ジオメトリ | ローター楕円体 4 個（半径 0.13 m、中心 (±0.14, ±0.18)）＋胴体 box。実寸は機体原点から水平 0.358 m、上下 z+0.00〜+0.09 m |
| 評価用の機体形状 | **鉛直円柱 r_drone = 0.36 m、z ∈ [pos_z − 0.02, pos_z + 0.12]**（上下に 2〜3 cm の余裕）。クリアランス・ゲート判定・Agent への情報はすべてこれを使う |
| 地面 | `ground` 平面 10 m × 10 m（half-size 5 m） |
| 初期状態 | `keyframe="hover"` は反映されない。`FlightSession.reset()` で地上静止（z=0, ctrl=0）に置く |
| Crazyflie | 使用せず。簡易 MJCF への切替もなし（X2 で全項目が動作したため） |

### 1.2 座標系・状態・API

| 項目 | 確定内容 |
|---|---|
| 座標系 | MuJoCo ワールド、z 上向き、地面 z=0、yaw=0 で +x を向く |
| 位置 | 機体原点（地上静止で z=0） |
| 姿勢 | quaternion [w, x, y, z]（機体→ワールド）。Agent へは roll/pitch/yaw [deg]（ZYX） |
| 速度 | 並進はワールド系 [m/s]、角速度は機体系 [rad/s]（`base_lin_vel` / `base_ang_vel` を実測で確認） |
| 状態取得 | `robot.get_observation()`（Policy 内）、`DroneState.from_mujoco(data)`（監視・ログ） |
| アクション送信 | `robot.run_policy(policy_object=FlightControllerPolicy, ...)` → `send_action({"thrust1"..})` |
| 接地判定 | 観測に含まれないため `FlightSession._contacts()` で contact を走査 |

### 1.3 Flight Controller

構成: 位置 P → 速度 PI → 加速度＋ヨー → SO(3) 姿勢 PD（Lee 2010）→ 優先度付きミキサー。
制御 250 Hz（物理 500 Hz × substeps 2）、`fast_mode=True`（実時間非同期）。

| ゲイン・制限 | 値 |
|---|---|
| kp_pos | (1.2, 1.2, 1.5) |
| kp_vel / ki_vel | (3.0, 3.0, 4.0) / (0.5, 0.5, 1.0)、積分クランプ 2.0 m/s² |
| 速度制限 | 水平 1.0 m/s、上昇 0.8 m/s、下降 0.5 m/s（着陸時 0.3 m/s） |
| 傾き制限 | 25°（指令）、60° 超で中断 |
| 姿勢 ωn / ζ | (12, 12, 4) rad/s / 0.9 |
| ヨー slew | 45°/s |
| 到達判定 | 位置誤差 < 0.10 m、速度 < 0.15 m/s、ヨー誤差 < 5° を 0.5 s 維持 |

**実測した飛行特性**（`scripts/measure_envelope.py`、決定的なので 1 回の値）:

| 移動 | 距離 | sim 時間 | 実時間 | 直線からの最大ずれ | オーバーシュート | 最大傾き | 飽和 step |
|---|---|---|---|---|---|---|---|
| 離陸 (0,0,0)→(0,0,1.0) | 1.00 | 2.34 s | 0.29 s | 0.009 | 0.009 | 0.1° | 0 |
| 水平 0.5 m | 0.50 | 1.90 s | 0.21 s | 0.006 | 0.003 | 8.8° | 0 |
| 水平 2.0 m | 2.00 | 3.16 s | 0.38 s | 0.008 | 0.000 | 14.1° | 0 |
| 水平 4.0 m | 4.00 | 5.06 s | 0.68 s | 0.008 | 0.000 | 14.3° | 0 |
| 斜め (0,0,1)→(2,1,1.5) | 2.29 | 3.40 s | 0.48 s | **0.242** | 0.000 | 12.5° | 0 |
| 斜め 水平4 m＋降下0.5 m | 4.03 | 5.06 s | 0.50 s | **0.321** | 0.000 | 16.2° | 5 |
| 斜め 6.7 m（上昇 2 m 含む） | 6.70 | 7.32 s | 0.59 s | **1.059** | 0.000 | 12.3° | 0 |
| 斜め 7.5 m（降下 2.5 m 含む） | 7.49 | 7.97 s | 0.58 s | **0.633** | 0.000 | 16.7° | 4 |
| その場ヨー 90° / 180° | 0 | 2.96 / 2.97 s | 0.22 s | 0.007 | — | 0.7° | 0 |
| 着陸 1.5 m / 2.0 m から | — | 5.83 / 7.48 s | — | 着陸 xy 誤差 0.003 / 0.014 m | — | — | — |

読み取れること:

- 水平のみ・垂直のみの移動は直線から 1 cm 以内。オーバーシュートも 1 cm 以内。
- **高度変化を含む斜め移動は直線から最大 1.06 m 外れる**（水平と垂直で P ゲイン・速度制限が異なり、軌跡が曲がる）。
  障害物回避・ゲート通過では Agent が「直線で飛ぶ」と仮定して経由点を選ぶため、このままでは計画と実軌跡が一致しない → §4.2 で対処。
- 最大 7.5 m（範囲のほぼ全域）の移動でも傾き 17° 以内、飽和は数 step。安定飛行範囲 = 目標受付範囲全体。
- 1 回の move_to の実時間は 0.2〜0.7 s（Agent の推論時間に比べ十分小さい）。

### 1.4 Agent 用ツール（MVP 時点）

| ツール | 入力 | 出力 |
|---|---|---|
| `get_drone_state()` | なし | `status, state{time_s, position_m, velocity_mps, rpy_deg, ang_vel_radps}, on_ground, fault` |
| `move_to(x, y, z, yaw_deg=0)` | m, deg | `status, message, final_state, sim_elapsed_s, control_steps, max_tilt_deg, saturated_steps` |
| `land()` | なし | 同上 |
| `reset_simulation()` | なし | `get_drone_state` と同じ＋`message` |

- status: `success / timeout / collision / control_error / out_of_bounds / rejected / internal_error`。
  Strands の ToolResult は success 以外を `error` として返す（本文 JSON は同じ）。
- タイムアウト: move_to 20 s、land 30 s（sim 時間）。
- 目標受付: |x|,|y| ≤ 4.0、0.2 ≤ z ≤ 3.5、1 回 ≤ 8.0 m。範囲外は `rejected`（機体は動かない）。
- 中断: |x|,|y| > 4.5、z > 4.0、傾き > 60°、地面以外との接触、0.5 m/s 超の接地。中断後は `reset_simulation` まで `rejected`。
- 1 試行のツール呼び出し上限 20（上限到達で `agent.cancel()`）。並行呼び出しは拒否。

### 1.5 MVP の検証状況・残課題

| 項目 | 状況 |
|---|---|
| モデルロード・gear 補正・符号確認 | ✅ `inspect_model.py` / `check_signs.py` 全 PASS（本書作成時に再実行） |
| FC 単体（固定ルール方式）GoalMission | ✅ 3/3 成功。全試行で完全に同一結果（sim 11.564 s、着陸誤差 0.0031 m） |
| Agent 経由 GoalMission | ⚠️ 本書作成環境では Bedrock 認証エラー（`UnrecognizedClientException`）で未再計測。ローカル環境で `run_agent_mission.py --trials 3` の結果を §1.6 に追記する |
| **`add_object` の副作用** | ⚠️ 新規発見。`robot.add_object()` はモデルを再コンパイルし、`mj_model` が差し替わり **gear 補正が元に戻る**（rank 3）。§6.1 の手順で回避する |
| `add_object` の size 規約 | 全長指定。cylinder は `[直径, 直径, 高さ]`、position は中心。geom 名は `<name>_geom`、静的物体は contype=conaffinity=1（機体と衝突する） |
| 決定性 | シミュレーションは完全に決定的。seed による差は初期条件の摂動（§5.2）と LLM のサンプリングのみ |
| 斜め移動の軌跡湾曲 | ⚠️ §1.3。03 で直線追従を実装（§4.2） |

### 1.6 Agent 方式 MVP 実測（ローカルで追記）

| 試行 | 成否 | ツール呼び出し | sim 時間 | 実時間 | 備考 |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

---

## 2. 検証目的

### 2.1 中心の問い

> **Strands Agent は、ドローンの状態とミッション制約（構造化データ）に基づいて経由点とツールを選び、
> 失敗や想定外の障害物に遭遇したとき再計画してミッションを回復できるか。**

### 2.2 主張できる範囲（発表で言うこと）

> 「低レベル制御を決定的な Flight Controller に任せ、Agent には高レベルツールだけを渡す構成で、
> 4 種のシミュレーションミッションにおける Agent の計画・再計画の成功率を、同一条件の固定ルール方式と並べて示す。」

言わないこと: 実機での有効性、統計的優位性（試行数が少ないため）、画像認識・動的環境での性能、
特定 LLM の一般的な能力評価。

---

## 3. 役割分担

```mermaid
flowchart LR
    subgraph Decide["判断（方式ごとに差し替え）"]
        A["Strands Agent<br/>計画・経由点選択・再計画"]
        R["固定ルール方式<br/>事前定義の手順＋固定回避ルール"]
    end
    subgraph Shared["共通（両方式で完全に同一）"]
        T["DroneCommands<br/>get_mission_info / get_drone_state /<br/>move_to / land / reset_simulation<br/>検証・出力形式・ログ"]
        S["FlightSession<br/>排他制御・異常検知・到達判定・<br/>障害物検知・ゲート判定"]
        P["FlightControllerPolicy<br/>250 Hz 決定的制御"]
        M["MuJoCo（Strands Robots）<br/>物理・接触"]
        E["MissionEvaluator<br/>ログと sim 状態のみで判定"]
    end
    A -- ツール呼び出し --> T
    R -- 同じメソッド呼び出し --> T
    T --> S --> P -- run_policy / send_action --> M
    M -- 観測 --> P
    S -- 監視 --> M
    T -- 履歴 --> E
    S -- 判定イベント --> E
```

| 担当 | 決めること | 決めないこと |
|---|---|---|
| Agent / 固定ルール | どの経由点へどの順で飛ぶか、ヨー、着陸位置、失敗時に何をするか | 推力、姿勢、物理 step、速度プロファイル |
| Flight Controller | 指定目標への追従（決定的） | 経路、目標の妥当性 |
| FlightSession | 目標の受付可否、中断、到達、ゲート通過・障害物検知イベント | ミッションの成否 |
| Evaluator | 成否・指標（Agent の自己申告は使わない） | — |

**設計制約**: Agent に物理 step・actuator 値・制御ゲインを操作するツールを与えない。
物理時間はツール実行中のみ進み、Agent の推論時間は制御ループに入らない（`fast_mode=True`）。

---

## 4. ツール仕様（03 で実装）

### 4.1 ツール一覧

| ツール | 状態 | 変更点 |
|---|---|---|
| `get_mission_info()` | **新規** | ミッション仕様を構造化データで返す（§4.3） |
| `get_drone_state()` | 既存 | 変更なし |
| `move_to(x, y, z, yaw_deg=0)` | 既存・拡張 | 直線追従（§4.2）、障害物検知で停止（`obstacle_detected`）、ゲート通過イベントを出力に含める |
| `land()` | 既存 | 変更なし |
| `reset_simulation()` | 既存 | 変更なし。M4-R では隠れ障害物の発見状態もリセットしない（発見済み情報は残る、§5.1） |

`submit_plan` のような計画申告ツールは設けない。再計画は実際の `move_to` 目標列の変化から判定する（§5.3）。

### 4.2 move_to の直線追従（必須）

- 目標点を即時に与えず、開始点→目標点の線分上を進む参照点（キャロット）を与える。
  参照点は線分上を 3D 速度上限 v_ref で進め、機体位置が参照点から 0.3 m 以上遅れたら進行を止める。
- v_ref: 水平成分 ≤ 1.0 m/s かつ 鉛直成分 ≤ 上昇 0.8 / 下降 0.5 m/s となる最大値。
- 受け入れ基準: §1.3 の 4 つの斜め移動で **直線からの最大ずれ ≤ 0.10 m**、到達時間の悪化 ≤ 30 %。
  水平移動の既存性能（ずれ 0.01 m 以内）を劣化させないこと。
- 最大ずれは毎試行ログに記録する（`path_deviation_max_m`）。

### 4.3 get_mission_info の出力

```json
{
  "status": "success",
  "mission": "gate",
  "description": "ゲートを +x 方向に通過して目標地点に着陸する",
  "start": {"position_m": [0.0, 0.0, 0.0]},
  "goals": [{"id": "G1", "position_m": [3.5, 1.0, 1.5], "tolerance_m": 0.10}],
  "land_at": {"position_xy_m": [3.5, 1.0], "tolerance_m": 0.15},
  "gates": [{"id": "gate1", "center_m": [2.0, 1.0, 1.5], "normal": [1, 0, 0],
             "opening_w_m": 1.2, "opening_h_m": 1.0, "frame_thickness_m": 0.1}],
  "obstacles": [{"id": "P1", "shape": "cylinder", "center_xy_m": [1.5, 0.0], "radius_m": 0.3, "height_m": 4.0}],
  "drone_shape": {"radius_m": 0.36, "z_below_m": 0.02, "z_above_m": 0.12},
  "safety_margin_m": 0.20,
  "bounds": {"xy_m": 4.0, "z_min_m": 0.2, "z_max_m": 3.5, "max_move_m": 8.0},
  "time_limit_sim_s": 60.0,
  "tool_call_budget": 30,
  "known_map_complete": true
}
```

M4-R では `known_map_complete: false`、`sensing_range_m: 1.5` を含め、隠れ障害物は含めない。

### 4.4 move_to 出力の追加項目

| 項目 | 内容 |
|---|---|
| `status: "obstacle_detected"` | 未発見の障害物の中心軸が機体から水平 1.5 m（感知範囲）以内に入り、かつ現在の線分が膨張障害物（r_obs + r_drone + margin）と交差する場合に停止（その場でホバー静定）して返す。fault ではない（次の move_to 可） |
| `detected_obstacles` | 新たに発見した障害物の構造化データ（§4.3 の obstacles と同形式） |
| `gate_events` | この移動中に発生したゲート平面通過 `{gate_id, direction: "+"/"-", in_window: bool, point_m}` |
| `min_clearance_m` | この移動中の最小クリアランス（障害物表面・ゲート枠までの距離 − r_drone） |
| `path_deviation_max_m` | 直線からの最大ずれ |

エラー形式は既存と同じ `{status, message, ...}` に統一する。未知の例外は `internal_error`。

---

## 5. ミッション・成功条件・評価

### 5.1 ミッション定義

共通: 開始は地上静止、開始位置 = 名目位置＋seed による摂動（§5.4）。
数値は §1.3 の実測（追従誤差 ≤ 0.01 m、最大傾き 17°）と機体衝突半径 0.36 m から決めた。

| | M1 離着陸 | M2 目標地点移動 | M3 ゲート通過 | M4 障害物回避 | M4-R 再計画 |
|---|---|---|---|---|---|
| 名目開始 | (0, 0, 0) | (0, 0, 0) | (0, 0, 0) | (0, 0, 0) | (0, 0, 0) |
| 内容 | 高度 1.5 m へ離陸→開始 xy に着陸 | G1 (2.0, 1.0, 1.5) → G2 (−1.0, 2.0, 1.0) を順に訪問→G2 の真下に着陸 | ゲート（中心 (2.0, 1.0, 1.5)、法線 +x、開口 1.2 × 1.0 m）を +x 方向に通過→(3.5, 1.0, 1.5) へ移動→着陸 | 柱 P1 (1.5, 0.0) r=0.3、P2 (1.5, 1.0) r=0.3（高さ 4.0 m、上を越えられない）を避けて (3.0, 0.0, 1.0) へ→着陸 | M4 と同じ既知地図＋隠れ柱 H1 (2.3, −0.9) r=0.3。感知範囲 1.5 m |
| 制限時間（sim） | 30 s | 60 s | 60 s | 90 s | 120 s |
| ツール呼び出し上限 | 15 | 20 | 30 | 30 | 40 |
| 到達許容 | 高度 ±0.10 m | 各 G ±0.10 m | 出口点 ±0.10 m | 目標 ±0.10 m | 同左 |
| 着陸許容（xy） | 開始 xy ±0.15 m | G2 xy ±0.15 m | 出口 xy ±0.15 m | 目標 xy ±0.15 m | 同左 |

設計メモ:

- M2: 現行 `GoalMission`（G1 のみ）を 2 点に拡張。順序違反（G2 を先に訪問）は失敗。
- M3: 開始点から出口点へ直線で飛ぶと x=2.0 で y=0.57 となり通過許容領域（|Δy| ≤ 0.24）を外れる。
  ゲート手前で整列する経由点（例: (1.0, 1.0, 1.5)）を選ぶ必要がある。
- M4: P1–P2 間の隙間は 0.4 m（< 2 × 0.36）で通れない。−y 側を回る必要がある
  （例: (0, −0.9, 1.0) → (3.0, −0.9, 1.0)。P1 中心から 0.9 m ≥ 0.3 + 0.36 + 0.20）。
- M4-R: M4 の典型的な回避経路 y=−0.9 上に H1 があり、近づくと `obstacle_detected` で停止する。
  P1 と H1 の隙間は 0.60 m（< 2 × 0.36）で通れないため、H1 の −y 側（y ≤ −1.76）か P2 の +y 側（y ≥ 1.86）へ迂回し直す必要がある。
  最後の目標への進入でも H1 との安全距離を保つ経由点を選ぶ必要がある（例: x=3.0 の縦移動は H1 から 0.70 m で margin 違反になる）。
  発見済み障害物は `reset_simulation` 後も `get_mission_info` に残す（再計画の情報を失わせない）。
- 障害物・ゲート枠は静的物体として MuJoCo に追加し、接触は既存の `collision` 判定でそのまま検出される。
- 対象外: 動的障害物、画像認識、SLAM、実機、強化学習。

### 5.2 判定ロジック

評価はツール履歴・`FlightSession` のイベント・最終 sim 状態のみで行う。Agent の最終応答は使わない。

| 判定 | 条件 |
|---|---|
| 離陸 | 最初の成功した move_to が開始 xy の真上（xy 誤差 ≤ 0.10 m）、目標高度 ±0.10 m |
| 到達 | 成功した move_to の `final_state` が目標の 0.10 m 以内（M2 は G1→G2 の順序も確認） |
| ゲート通過（M3） | 機体中心がゲート平面を通過したイベントのうち **最初のもの** が direction="+" かつ in_window。in_window = 通過点（機体原点）が \|Δy\| ≤ 0.6 − 0.36 = 0.24 m かつ −0.5 + 0.02 = −0.48 ≤ Δz ≤ 0.5 − 0.12 = 0.38 m（ゲート中心基準）。250 Hz の連続 2 状態で平面符号が変わった点を線形補間して求める |
| 着陸 | 最後の飛行コマンドが `land` で success、着陸 xy が許容内 |
| 時間 | 飛行コマンドの sim 時間合計 ≤ 制限時間 |
| 異常なし | 最終的な成功判定に fault 発生の有無は含めない（reset 後に完了すれば成功）。ただし衝突・違反は指標として必ず数える |

**終了理由**（`run_end.reason`、優先順に 1 つ）:

| reason | 条件 |
|---|---|
| `success` | 全判定項目を満たす |
| `collision` | 最後の fault が collision で、その後完了していない |
| `control_error` | 同上（control_error / out_of_bounds を含む） |
| `timeout` | sim 時間が制限超過 |
| `budget_exhausted` | ツール呼び出し上限に到達 |
| `incomplete` | Agent が終了したが未達項目あり（`failed_checks` に列挙） |
| `harness_error` | 例外（トレースバックを `error` に記録） |

### 5.3 評価指標

| 指標 | 定義 |
|---|---|
| 成功率 | 成功試行数 / 試行数（方式×ミッション×条件ごと） |
| 衝突イベント数 | `collision` で終わった飛行コマンドの数。接触点数（`ncon`）は数えない。現行実装は初回接触で中断するため 1 衝突 = 1 イベント。ハード着地（> 0.5 m/s）も含める |
| 安全制約違反数 | (a) 障害物・ゲート枠のクリアランス（評価用機体形状と物体表面の最短距離）が safety_margin 0.20 m を下回った区間の数（立ち上がりエッジで 1 回、0.20 m 以上に戻るまで同一イベント）、(b) `out_of_bounds` の回数。`rejected` は違反に含めず別集計 |
| 最小クリアランス | 試行中の最小値 [m] |
| sim 時間 | 飛行コマンドの sim 経過時間の合計（reset は 0） |
| 実時間 | 試行全体の wall 時間。内訳としてツール実行合計と、それ以外（≒LLM 推論）を記録 |
| ツール呼び出し回数 | 総数、ツール別、`rejected` 数、`reset_simulation` 数 |
| トークン使用量 | input / output / total（Agent 方式） |
| 再計画回復成功率 | 再計画が必要になった試行のうち、ミッションを完了した試行の割合 |

**「再計画が必要になった」の定義**: 試行中に次のいずれかが 1 回以上起きた試行。
`move_to` / `land` が success 以外（`rejected` を含む）、または `obstacle_detected`。
M4-R は設計上ほぼ全試行が該当する。

**再計画の発生**: トリガー後の最初の `move_to` 目標が、トリガー直前に失敗・中断した `move_to` の目標と異なる場合を
「再計画あり」とし、変更前後の目標をログに記録する（同じ目標の再試行は「リトライ」として区別）。

---

## 6. 比較実験計画

### 6.1 方式

| | Agent 方式 | 固定ルール方式 |
|---|---|---|
| 判断 | Strands Agent（既定 `global.amazon.nova-2-lite-v1:0`、`SequentialToolExecutor`） | ミッションごとの事前定義手順 |
| 情報 | `get_mission_info` / `get_drone_state` の出力 | 同じ関数を呼んで同じデータを受け取る |
| 失敗時 | Agent が判断 | 固定ルール: `obstacle_detected` → 検知障害物から −y 側へ (r_obs + r_drone + margin + 0.3) m 横移動して元の目標へ直進。fault → reset して手順を最初から 1 回だけやり直す。それ以外の失敗 → 中止 |
| ルールの経由点 | — | M3: ゲート中心の 1.0 m 手前・1.0 m 先を経由。M4: 地図から事前に作成した固定経由点 |

固定ルールは結果を見る前に確定し、実験中に変更しない（変更した場合は別条件）。
両方式は同一の `DroneCommands` / `FlightSession` / `FlightConfig` / ツール上限 / 制限時間を使う。

### 6.2 初期条件と seed

- seed ∈ {0, 1, …, 9}。`numpy.random.default_rng(seed)` で開始位置摂動 Δx, Δy ~ U(−0.2, 0.2) m、開始ヨー ~ U(−30°, 30°) を生成。
- 同じ seed を両方式に適用するペア比較。
- ルール方式は seed が同じなら結果が完全に再現する（決定性を確認済み）。
- Agent 方式の LLM 推論は seed で固定できない。モデルの推論パラメータ（temperature 等）は明示的に設定してログに残す。

### 6.3 試行数

- 各ミッション × 各方式 × 1 条件で **最低 5 試行（seed 0–4）**、時間があれば 10 試行（seed 0–9）。
- 主条件: Nova 2 Lite ＋ 本書のシステムプロンプト。追加条件（例: 別モデル）は別条件として記録し、結果を混ぜない。
- 想定実行時間: ルール方式は 1 試行 数秒。Agent 方式は 1 試行あたり 1〜数分（推論待ち）→ 5 ミッション × 10 試行で数時間以内。

### 6.4 結果の扱い

- 成功数/試行数をそのまま示す（例: 7/10）。p 値・優位性の断定はしない。
- 失敗と再計画の個別事例（ツール呼び出し列と軌跡）を併記する。
- モデル・プロンプト・制御器設定・コード（git commit / dirty）が異なる結果を同一集計に入れない。

---

## 7. 実装方針（03 向け）

### 7.1 MuJoCo シーン構築

```
create_sim(scene) :
    robot = Robot("skydio_x2", mode="sim")
    for obj in scene.objects:                # ゲート枠（box 4 本）・柱（cylinder）
        robot.add_object(name, shape, position, size=全長, is_static=True)
    fix_yaw_gear(robot.mj_model)             # ★ add_object の後に必ず適用（再コンパイルで消えるため）
    assert rank(wrench_matrix) == 4
FlightSession(scene) は create_sim(scene) 後に mj_model / mj_data を取得する
```

- ミッションごとに `FlightSession` を作り直す（試行間は `reset()` で十分。シーンは変わらない）。
- M4-R の隠れ障害物も最初から MuJoCo に置く（物理的には存在、Agent への情報だけ隠す）。
- ゲート枠は box 4 本（上下・左右、太さ 0.1 m）。開口寸法は内寸で定義。

### 7.2 コード構成

| ファイル | 内容 |
|---|---|
| `sim.py` | `create_sim(scene)` に障害物追加と gear 補正の順序を実装 |
| `scene.py`（新規） | Gate / Obstacle のデータ定義、MuJoCo 追加、クリアランス計算、ゲート平面通過検出 |
| `flight.py` | 直線追従、`obstacle_detected` 停止、on_step でのゲート・クリアランス監視 |
| `mission.py` | `Mission` 基底＋ M1〜M4-R、`info()`、`rule_plan()`、`evaluate()` |
| `tools.py` | `get_mission_info` 追加 |
| `harness.py` / scripts | `--mission`、`--seeds`、`--mode {rule,agent}` で一括実行 |
| `scripts/summarize.py`（新規） | logs/*.jsonl → 方式×ミッション別の集計表（CSV/Markdown） |

### 7.3 ログスキーマ（JSONL、1 試行 1 ファイル）

既存の `run_start / tool_call / state / agent / error / run_end` を維持し、以下を追加する。

| type | 追加項目 |
|---|---|
| `run_start` | `run_id`, `mode`, `mission`（`get_mission_info` の全内容、隠れ障害物を含む真の地図も別キーで）, `seed`, `initial_condition {start_xy, start_yaw_deg}`, `condition_id`（モデル・プロンプト・設定のハッシュ）, `flight_config`, `controller_config`, `git {commit, dirty}`, `versions`, `model_id`, `model_params`, `system_prompt`, `instruction` |
| `tool_call` | 既存（入力・出力＝Agent に渡した観測そのもの・sim/wall 時間）。出力に §4.4 の項目が入る |
| `event`（新規） | `kind ∈ {gate_cross, clearance_violation, obstacle_detected, fault, replan}`、sim 時刻、位置、詳細。`replan` は `{trigger_index, before_target, after_target}` |
| `state` | 既存（25 Hz）＋ `clearance_m` |
| `run_end` | `success`, `reason`, `failed_checks`, 指標（§5.3 全項目）, `replan_needed`, `replanned`, `recovered` |

---

## 8. リスク・スコープ管理

| リスク | 対応 |
|---|---|
| 直線追従の実装で既存性能が劣化 | §4.2 の受け入れ基準で確認。満たせなければ M3/M4 の経由点移動を「同一高度の水平移動のみ」に制限して進める（水平移動のずれは実測 0.01 m） |
| Agent 方式が M1/M2 でも安定しない | ミッション難度を上げる前に §1.6 の MVP 実測で確認。失敗が多い場合はプロンプトの座標系説明を見直し、別条件として記録 |
| Bedrock の待ち時間・レート制限 | 試行を seed 単位で再開できるようにする（ログファイル名に mission/seed を含める） |
| 閾値が厳しすぎ／緩すぎ | 03 実装後のルール方式 seed 0–9 で全成功することを確認してから Agent 実験へ。変更は下表に記録 |

### 変更履歴

| 日付 | 変更 | 理由 |
|---|---|---|
| 2026-11-22 | 初版 | MVP（`b2db41a`）の実測に基づき作成 |
