# セットアップガイド

## 環境要件

- Python 3.8以上
- 8GB以上のRAM（推奨: 16GB以上）
- GPU（オプション、ColBERT高速化用）

## インストール手順

### 1. 仮想環境の作成

```powershell
# PowerShellで実行
cd C:\Users\yasun\LangChain\learning-langchain\deepagent-rag-kasensabo

# 仮想環境作成
python -m venv venv

# 仮想環境有効化
.\venv\Scripts\Activate.ps1
```

### 2. 依存パッケージのインストール

```powershell
# 基本パッケージ
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. PyTorchのインストール（GPU使用時）

```powershell
# CUDA 12.1対応版（GPUあり）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU版（GPUなし）
pip install torch torchvision torchaudio
```

### 4. インストール確認

```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import sentence_transformers; print(f'Sentence-Transformers OK')"
```

## クイックスタート

### 最小限の動作確認

```powershell
# 簡単なテスト実行
python quick_start.py
```

### フル機能のデモ実行

```powershell
# 複数クエリでのテスト
python main.py
```

## 各モジュールの単体テスト

### Selector Agent

```powershell
cd src
python selector_agent.py
```

### Naive RAG

```powershell
cd src
python naive_rag.py
```

### ColBERT RAG

```powershell
cd src
python colbert_rag.py
```

## トラブルシューティング

### Issue 1: ModuleNotFoundError

```powershell
# パス確認
$env:PYTHONPATH = "C:\Users\yasun\LangChain\learning-langchain\deepagent-rag-kasensabo\src"
```

### Issue 2: CUDA out of memory

ColBERTのサンプリング比率を下げる:

```python
# src/config.py を編集
COLBERT_SAMPLE_RATIO = 0.3  # 0.5 → 0.3に変更
```

### Issue 3: 日本語文字化け

```powershell
# PowerShellのエンコーディング設定
$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
```

### Issue 4: モデルダウンロードエラー

```powershell
# プロキシ設定（必要な場合）
$env:HTTP_PROXY = "http://proxy.example.com:8080"
$env:HTTPS_PROXY = "http://proxy.example.com:8080"
```

## 次のステップ

1. **カスタムクエリの実行**: `main.py` を編集して独自の質問を追加
2. **エージェントの拡張**: 新しいエージェントを追加してハーネスを拡張
3. **ベンチマーク実行**: `src/prepare_200q_benchmark.py` でベンチマーク準備
4. **パラメータチューニング**: `src/config.py` で各種設定を調整

## 参考リソース

- [README.md](README.md) - プロジェクト概要
- [src/deep_agents_harness.py](src/deep_agents_harness.py) - ハーネス実装
- [requirements.txt](requirements.txt) - 依存パッケージ一覧

## サポート

問題が発生した場合は、以下を確認してください:

1. Python バージョン: `python --version`
2. パッケージバージョン: `pip list`
3. GPUステータス: `nvidia-smi` (GPU使用時)
4. ログ出力: 実行時のエラーメッセージを確認

---

**注意**: 初回実行時は、HuggingFaceからモデルをダウンロードするため時間がかかります（数GB）。
