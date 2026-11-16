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
```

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
  ヨーを独立に制御できない。本リポジトリでは実行時に gear のヨー成分を対角パターンへ補正して使用する。
