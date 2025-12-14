"""
Deep Agent RAG Chatbot
ハーネス構成のRAGシステムを使用したインタラクティブチャットボット
"""

import sys
import logging
from pathlib import Path
from datetime import datetime

# srcディレクトリをパスに追加
sys.path.insert(0, str(Path(__file__).parent / "src"))

from deep_agents_harness import create_default_harness

# ログ設定
logging.basicConfig(
    level=logging.WARNING,  # Chatbotでは警告以上のみ表示
    format='%(asctime)s - %(levelname)s - %(message)s'
)


class RAGChatbot:
    """Deep Agentsハーネスを使用したRAGチャットボット"""
    
    def __init__(self):
        self.harness = None
        self.conversation_history = []
        self.session_start = None
        
    def initialize(self):
        """チャットボット初期化"""
        print("\n" + "="*80)
        print("Deep Agent RAG Chatbot - 河川砂防技術基準 知識ベース")
        print("="*80)
        print("\n初期化中...")
        
        try:
            self.harness = create_default_harness()
            self.harness.initialize_all()
            self.session_start = datetime.now()
            
            print("✓ 初期化完了\n")
            print("利用可能なRAGシステム:")
            print("  • Naive RAG: 概念的な質問に最適（高速）")
            print("  • ColBERT RAG: 具体的な数値・基準値の質問に最適（高精度）")
            print("\nシステムが自動的に最適なRAGを選択します。\n")
            return True
            
        except Exception as e:
            print(f"✗ 初期化エラー: {e}")
            return False
    
    def process_query(self, user_input: str):
        """ユーザークエリを処理"""
        try:
            # ハーネスで実行
            result = self.harness.execute_pipeline(user_input)
            
            if result.get("final_answer"):
                answer = result["final_answer"]
                
                # 会話履歴に記録
                self.conversation_history.append({
                    "query": user_input,
                    "selected_system": answer["selected_system"],
                    "granularity": answer["granularity"],
                    "confidence": answer["retrieval_confidence"],
                    "time_ms": result["total_time_ms"],
                    "timestamp": datetime.now()
                })
                
                return {
                    "success": True,
                    "documents": answer["retrieved_documents"],
                    "system": answer["selected_system"],
                    "granularity": answer["granularity"],
                    "confidence": answer["retrieval_confidence"],
                    "time_ms": result["total_time_ms"]
                }
            else:
                return {
                    "success": False,
                    "error": result.get("error", "Unknown error")
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def format_response(self, result: dict):
        """レスポンスをフォーマット"""
        if not result["success"]:
            return f"\n❌ エラー: {result['error']}\n"
        
        output = []
        output.append(f"\n{'='*80}")
        
        # システム情報
        system_name = "Naive RAG（高速）" if result["system"] == "naive_rag" else "ColBERT RAG（高精度）"
        granularity_name = "具体的な質問" if result["granularity"] == "fine" else "概念的な質問"
        
        output.append(f"📊 使用システム: {system_name}")
        output.append(f"🎯 質問タイプ: {granularity_name}")
        output.append(f"⚡ 応答時間: {result['time_ms']:.2f}ms")
        output.append(f"📈 信頼度: {result['confidence']:.2%}")
        output.append(f"\n{'='*80}")
        
        # 検索結果
        output.append(f"\n📚 検索結果（上位{len(result['documents'][:3])}件）:\n")
        
        for i, (content, score, metadata) in enumerate(result["documents"][:3], 1):
            output.append(f"【結果 {i}】スコア: {score:.4f}")
            output.append(f"出典: {metadata.get('source', 'Unknown')}")
            
            # 内容を適切に整形
            preview = content.strip()[:300]
            if len(content) > 300:
                preview += "..."
            
            output.append(f"\n{preview}\n")
            output.append("-" * 80)
        
        return "\n".join(output)
    
    def show_statistics(self):
        """統計情報を表示"""
        if not self.conversation_history:
            print("\n📊 まだ質問がありません。")
            return
        
        print("\n" + "="*80)
        print("📊 セッション統計")
        print("="*80)
        
        total_queries = len(self.conversation_history)
        avg_time = sum(h["time_ms"] for h in self.conversation_history) / total_queries
        
        system_usage = {}
        for h in self.conversation_history:
            system = h["selected_system"]
            system_usage[system] = system_usage.get(system, 0) + 1
        
        print(f"\n総質問数: {total_queries}")
        print(f"平均応答時間: {avg_time:.2f}ms")
        print(f"セッション時間: {(datetime.now() - self.session_start).total_seconds():.1f}秒")
        
        print(f"\nシステム使用率:")
        for system, count in system_usage.items():
            system_name = "Naive RAG" if system == "naive_rag" else "ColBERT RAG"
            percentage = (count / total_queries) * 100
            print(f"  • {system_name}: {count}回 ({percentage:.1f}%)")
        
        print()
    
    def show_help(self):
        """ヘルプメッセージを表示"""
        print("\n" + "="*80)
        print("📖 使い方")
        print("="*80)
        print("""
コマンド:
  質問を入力    : RAGシステムで検索
  /stats       : 統計情報を表示
  /history     : 会話履歴を表示
  /help        : このヘルプを表示
  /quit, /exit : チャットボットを終了

質問例:
  • 堤防の天端幅は何メートルですか？（具体的→ColBERT）
  • 河川管理とは何ですか？（概念的→Naive RAG）
  • コンクリートの設計基準強度は？（具体的→ColBERT）
  • ダムの種類について教えてください（概念的→Naive RAG）
""")
    
    def show_history(self):
        """会話履歴を表示"""
        if not self.conversation_history:
            print("\n📝 まだ会話履歴がありません。")
            return
        
        print("\n" + "="*80)
        print("📝 会話履歴")
        print("="*80)
        
        for i, h in enumerate(self.conversation_history, 1):
            system = "Naive" if h["selected_system"] == "naive_rag" else "ColBERT"
            print(f"\n[{i}] {h['timestamp'].strftime('%H:%M:%S')}")
            print(f"質問: {h['query']}")
            print(f"システム: {system} | 時間: {h['time_ms']:.0f}ms | 信頼度: {h['confidence']:.2%}")
    
    def run(self):
        """チャットボットのメインループ"""
        if not self.initialize():
            return
        
        self.show_help()
        
        print("\n💬 質問を入力してください（/help でヘルプ表示）\n")
        
        while True:
            try:
                # ユーザー入力
                user_input = input("あなた: ").strip()
                
                if not user_input:
                    continue
                
                # コマンド処理
                if user_input.lower() in ["/quit", "/exit"]:
                    print("\n👋 チャットボットを終了します。")
                    self.show_statistics()
                    break
                
                elif user_input.lower() == "/help":
                    self.show_help()
                    continue
                
                elif user_input.lower() == "/stats":
                    self.show_statistics()
                    continue
                
                elif user_input.lower() == "/history":
                    self.show_history()
                    continue
                
                # 質問処理
                print("\n🔍 検索中...")
                result = self.process_query(user_input)
                response = self.format_response(result)
                print(response)
                
            except KeyboardInterrupt:
                print("\n\n👋 チャットボットを終了します。")
                self.show_statistics()
                break
            
            except Exception as e:
                print(f"\n❌ エラーが発生しました: {e}")
                continue
        
        # クリーンアップ
        if self.harness:
            print("\nクリーンアップ中...")
            self.harness.cleanup_all()
            print("✓ 完了\n")


def main():
    """メイン実行"""
    chatbot = RAGChatbot()
    chatbot.run()


if __name__ == "__main__":
    main()
