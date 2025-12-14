"""
Quick Start - 簡易実行スクリプト
Deep Agent RAGの基本的な使い方を示すサンプル
"""

import sys
from pathlib import Path

# srcディレクトリをパスに追加
sys.path.insert(0, str(Path(__file__).parent / "src"))

from deep_agents_harness import create_default_harness


def quick_start():
    """クイックスタート"""
    print("\n" + "=" * 80)
    print("Deep Agent RAG - Quick Start")
    print("=" * 80)
    
    # 1. ハーネス作成
    print("\n[1] ハーネス作成中...")
    harness = create_default_harness()
    
    # 2. 初期化
    print("\n[2] エージェント初期化中...")
    harness.initialize_all()
    
    # 3. クエリ実行
    print("\n[3] クエリ実行\n")
    
    query = "堤防の天端幅は何メートルですか？"
    print(f"質問: {query}")
    
    result = harness.execute_pipeline(query)
    
    if result.get("final_answer"):
        answer = result["final_answer"]
        print(f"\n結果:")
        print(f"  選択システム: {answer['selected_system']}")
        print(f"  粒度判定: {answer['granularity']}")
        print(f"  実行時間: {result['total_time_ms']:.2f}ms")
        print(f"  取得文書: {len(answer['retrieved_documents'])}件")
        
        print(f"\n最も関連性の高い文書:")
        if answer['retrieved_documents']:
            content, score, metadata = answer['retrieved_documents'][0]
            print(f"  スコア: {score:.4f}")
            print(f"  内容: {content[:200]}...")
    
    # 4. クリーンアップ
    print("\n[4] クリーンアップ")
    harness.cleanup_all()
    
    print("\n" + "=" * 80)
    print("完了!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    quick_start()
