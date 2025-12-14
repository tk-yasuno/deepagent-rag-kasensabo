# プロジェクト作成サマリー

## 作成日時
2025年12月14日

## プロジェクト名
Deep Agent RAG - 河川砂防技術基準RAGシステム

## 作成場所
C:\Users\yasun\LangChain\learning-langchain\deepagent-rag-kasensabo

## プロジェクト概要

Deep Agentsライブラリのアーキテクチャを活用した、ハーネス構成のRAGシステム。
複数のエージェントが協調動作し、質問の粒度に応じて最適なRAG（Naive/ColBERT）を自動選択。

## 作成されたファイル一覧

### ルートディレクトリ
- `README.md` - プロジェクト概要・使用方法
- `SETUP.md` - セットアップガイド
- `requirements.txt` - 依存パッケージ一覧
- `main.py` - メインエントリポイント（デモ実行）
- `quick_start.py` - クイックスタートスクリプト

### src/ (ソースコード)
- `config.py` - システム設定ファイル
- `deep_agents_harness.py` - **コア**: ハーネス実装（380行）
- `selector_agent.py` - セレクターエージェント（質問分類）
- `naive_rag.py` - Naive RAGモジュール（FAISS検索）
- `colbert_rag.py` - ColBERT RAGモジュール（トークンレベル検索）
- `kasensabo_vocab.py` - 語彙定義（コピー）
- `prepare_200q_benchmark.py` - ベンチマーク準備（コピー）
- `__init__.py` - パッケージ初期化

### data/ (データ)
- `kasensabo_knowledge_base/` - 8つのMarkdown知識ベースファイル
  - 00_training_overview_2025.md
  - 01_training_chousa_2025.md
  - 02_training_keikaku_kihon_2025.md
  - 03_training_keikaku_shisetsu_2025.md
  - 04_training_sekkei_2025.md
  - 05_training_ijikanri_kasen_2025.md
  - 06_training_ijikanri_dam_2025.md
  - 07_training_ijikanri_sabo_2025.md

### その他のディレクトリ
- `models/` - モデル保存用（空）
- `output/` - 実行結果保存用（空）
- `tests/` - テストコード用（空）

## 主な機能

### 1. Deep Agentsハーネス
- **BaseAgent**: エージェントの基底クラス
- **SelectorAgent**: 質問の粒度を判定
- **RAGAgent**: Naive/ColBERT RAG実行
- **DeepAgentsHarness**: パイプライン実行・統計管理

### 2. RAGシステム
- **Naive RAG**: Sentence-Transformers + FAISS（高速）
- **ColBERT RAG**: トークンレベルMaxSim検索（高精度）

### 3. ハーネスの特徴
- モジュラー設計で拡張性が高い
- 各エージェントを独立してテスト可能
- 実行履歴・統計の自動追跡
- 動的なエージェント登録

## アーキテクチャ図

```
Query → Selector Agent (粒度判定)
          ↓
          ├─→ Naive RAG Agent (粗い粒度)
          └─→ ColBERT RAG Agent (細かい粒度)
                ↓
            Retrieved Documents
```

## 次のステップ

### すぐに実行できること
1. `python quick_start.py` - 簡易デモ実行
2. `python main.py` - 複数クエリテスト
3. `cd src && python selector_agent.py` - 個別モジュールテスト

### 拡張可能な機能
1. **Validator Agent**: 回答の妥当性検証
2. **Generator Agent**: LLMによる回答生成
3. **Feedback Loop**: ユーザーフィードバックの活用
4. **Multi-Agent**: 複数エージェントの協調動作
5. **REST API**: Web APIとして公開

## 技術スタック

- **言語**: Python 3.8+
- **DLフレームワーク**: PyTorch, Transformers
- **検索**: FAISS, Sentence-Transformers, ColBERT
- **LangChain**: 文書処理
- **アーキテクチャ**: Deep Agents パターン

## パフォーマンス目標

| メトリクス | 目標値 |
|----------|--------|
| 平均実行時間 | < 100ms |
| 粒度判定精度 | > 90% |
| 検索精度 | > 80% |
| メモリ使用量 | < 4GB |

## 学習リソース

- [README.md](README.md) - 詳細な使用方法
- [SETUP.md](SETUP.md) - インストール手順
- [src/deep_agents_harness.py](src/deep_agents_harness.py) - 実装コード

## コントリビューション

新しいエージェントの追加や機能改善の提案を歓迎します！

---

**作成者**: GitHub Copilot (Claude Sonnet 4.5)
**プロジェクトタイプ**: Deep Agents ハーネス構成RAGシステム
**ステータス**: ✅ 初期構築完了
