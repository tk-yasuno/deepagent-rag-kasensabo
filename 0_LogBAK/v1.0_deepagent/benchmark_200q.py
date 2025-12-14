"""
Deep Agent RAG - 200問ベンチマーク実行
Harness構成でNaive RAGとColBERT RAGの性能を評価
"""

import sys
import json
import time
import logging
import numpy as np
from pathlib import Path
from datetime import datetime

# srcディレクトリをパスに追加
sys.path.insert(0, str(Path(__file__).parent / "src"))

from deep_agents_harness import create_default_harness

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 質問ファイルのパス
QUESTIONS_FILE = Path("benchQ/questions_200.json")


def load_200_questions():
    """questions_200.jsonから200問を読み込む"""
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(f"Question file not found: {QUESTIONS_FILE}")
    
    with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    questions = []
    for q in data['questions']:
        questions.append({
            "id": str(q['id']),
            "question": q['question'],
            "granularity": q['granularity'],
            "category": q['category']
        })
    
    return questions


def run_benchmark(harness, questions):
    """ベンチマーク実行"""
    logger.info(f"Starting benchmark with {len(questions)} questions")
    
    results = []
    naive_times = []
    colbert_times = []
    naive_scores = []
    colbert_scores = []
    
    for i, q in enumerate(questions, 1):
        logger.info(f"\nQuery {i}/{len(questions)}: {q['question'][:50]}...")
        
        # クエリ実行
        result = harness.execute_pipeline(q['question'])
        
        if result.get("final_answer"):
            answer = result["final_answer"]
            
            # 結果を記録
            result_data = {
                "question_id": q['id'],
                "question": q['question'],
                "granularity": q['granularity'],
                "category": q['category'],
                "selected_system": answer['selected_system'],
                "selector_confidence": answer['selector_confidence'],
                "retrieval_confidence": answer['retrieval_confidence'],
                "execution_time_ms": result['total_time_ms'],
                "num_documents": len(answer['retrieved_documents']),
                "top_score": float(answer['retrieved_documents'][0][1]) if answer['retrieved_documents'] else 0.0,
                "avg_score": float(np.mean([doc[1] for doc in answer['retrieved_documents']])) if answer['retrieved_documents'] else 0.0
            }
            
            results.append(result_data)
            
            # システム別の統計
            if answer['selected_system'] == 'naive_rag':
                naive_times.append(result['total_time_ms'])
                naive_scores.append(result_data['avg_score'])
            else:
                colbert_times.append(result['total_time_ms'])
                colbert_scores.append(result_data['avg_score'])
        else:
            logger.warning(f"  Error: {result.get('error', 'Unknown error')}")
        
        # 進捗表示
        if i % 20 == 0:
            logger.info(f"  Progress: {i}/{len(questions)} ({i*100//len(questions)}%)")
    
    return results, {
        'naive_times': naive_times,
        'colbert_times': colbert_times,
        'naive_scores': naive_scores,
        'colbert_scores': colbert_scores
    }


def compute_statistics(results, raw_stats):
    """統計情報を計算"""
    logger.info("\nComputing statistics...")
    
    # 全体統計
    all_times = [r['execution_time_ms'] for r in results]
    all_scores = [r['avg_score'] for r in results]
    
    # 粒度別統計
    fine_results = [r for r in results if r['granularity'] == 'fine']
    coarse_results = [r for r in results if r['granularity'] == 'coarse']
    
    fine_times = [r['execution_time_ms'] for r in fine_results]
    coarse_times = [r['execution_time_ms'] for r in coarse_results]
    
    fine_scores = [r['avg_score'] for r in fine_results]
    coarse_scores = [r['avg_score'] for r in coarse_results]
    
    # システム別統計
    naive_results = [r for r in results if r['selected_system'] == 'naive_rag']
    colbert_results = [r for r in results if r['selected_system'] == 'colbert_rag']
    
    stats = {
        "overall": {
            "total_questions": len(results),
            "avg_time_ms": float(np.mean(all_times)),
            "median_time_ms": float(np.median(all_times)),
            "std_time_ms": float(np.std(all_times)),
            "avg_score": float(np.mean(all_scores)),
            "median_score": float(np.median(all_scores)),
            "std_score": float(np.std(all_scores))
        },
        "by_granularity": {
            "fine": {
                "count": len(fine_results),
                "avg_time_ms": float(np.mean(fine_times)) if fine_times else 0,
                "avg_score": float(np.mean(fine_scores)) if fine_scores else 0
            },
            "coarse": {
                "count": len(coarse_results),
                "avg_time_ms": float(np.mean(coarse_times)) if coarse_times else 0,
                "avg_score": float(np.mean(coarse_scores)) if coarse_scores else 0
            }
        },
        "by_system": {
            "naive_rag": {
                "count": len(naive_results),
                "usage_rate": len(naive_results) / len(results) * 100,
                "avg_time_ms": float(np.mean(raw_stats['naive_times'])) if raw_stats['naive_times'] else 0,
                "avg_score": float(np.mean(raw_stats['naive_scores'])) if raw_stats['naive_scores'] else 0
            },
            "colbert_rag": {
                "count": len(colbert_results),
                "usage_rate": len(colbert_results) / len(results) * 100,
                "avg_time_ms": float(np.mean(raw_stats['colbert_times'])) if raw_stats['colbert_times'] else 0,
                "avg_score": float(np.mean(raw_stats['colbert_scores'])) if raw_stats['colbert_scores'] else 0
            }
        }
    }
    
    return stats


def print_summary(stats):
    """サマリーを表示"""
    print("\n" + "="*80)
    print("BENCHMARK RESULTS SUMMARY - 200 Questions")
    print("="*80)
    
    print(f"\n【全体統計】")
    print(f"  総質問数: {stats['overall']['total_questions']}")
    print(f"  平均実行時間: {stats['overall']['avg_time_ms']:.2f}ms")
    print(f"  中央値実行時間: {stats['overall']['median_time_ms']:.2f}ms")
    print(f"  平均スコア: {stats['overall']['avg_score']:.4f}")
    print(f"  中央値スコア: {stats['overall']['median_score']:.4f}")
    
    print(f"\n【粒度別統計】")
    print(f"  Fine-grained ({stats['by_granularity']['fine']['count']}問):")
    print(f"    平均時間: {stats['by_granularity']['fine']['avg_time_ms']:.2f}ms")
    print(f"    平均スコア: {stats['by_granularity']['fine']['avg_score']:.4f}")
    
    print(f"  Coarse-grained ({stats['by_granularity']['coarse']['count']}問):")
    print(f"    平均時間: {stats['by_granularity']['coarse']['avg_time_ms']:.2f}ms")
    print(f"    平均スコア: {stats['by_granularity']['coarse']['avg_score']:.4f}")
    
    print(f"\n【システム別統計】")
    print(f"  Naive RAG ({stats['by_system']['naive_rag']['count']}回, {stats['by_system']['naive_rag']['usage_rate']:.1f}%):")
    print(f"    平均時間: {stats['by_system']['naive_rag']['avg_time_ms']:.2f}ms")
    print(f"    平均スコア: {stats['by_system']['naive_rag']['avg_score']:.4f}")
    
    print(f"  ColBERT RAG ({stats['by_system']['colbert_rag']['count']}回, {stats['by_system']['colbert_rag']['usage_rate']:.1f}%):")
    print(f"    平均時間: {stats['by_system']['colbert_rag']['avg_time_ms']:.2f}ms")
    print(f"    平均スコア: {stats['by_system']['colbert_rag']['avg_score']:.4f}")
    
    print("\n" + "="*80)


def main():
    """メイン実行"""
    logger.info("=" * 80)
    logger.info("Deep Agent RAG - 200 Question Benchmark")
    logger.info("=" * 80)
    
    # 出力ディレクトリ作成
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    # 質問読み込み
    logger.info("\n[1] Loading 200 questions from file...")
    questions = load_200_questions()
    logger.info(f"  ✓ Loaded {len(questions)} questions from {QUESTIONS_FILE}")
    logger.info(f"    - Fine-grained: {sum(1 for q in questions if q['granularity'] == 'fine')}")
    logger.info(f"    - Coarse-grained: {sum(1 for q in questions if q['granularity'] == 'coarse')}")
    
    # ハーネス作成
    logger.info("\n[2] Creating harness...")
    harness = create_default_harness()
    
    # 初期化
    logger.info("\n[3] Initializing all agents...")
    harness.initialize_all()
    
    # ベンチマーク実行
    logger.info("\n[4] Running benchmark...")
    start_time = time.time()
    results, raw_stats = run_benchmark(harness, questions)
    total_time = time.time() - start_time
    
    logger.info(f"\n✓ Benchmark completed in {total_time:.1f}s ({total_time/60:.1f}min)")
    
    # 統計計算
    logger.info("\n[5] Computing statistics...")
    stats = compute_statistics(results, raw_stats)
    
    # 結果保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"benchmark_results_200q_{timestamp}.json"
    
    output_data = {
        "metadata": {
            "timestamp": timestamp,
            "total_questions": len(questions),
            "total_time_seconds": total_time
        },
        "statistics": stats,
        "detailed_results": results
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n✓ Results saved to: {output_file}")
    
    # サマリー表示
    print_summary(stats)
    
    # クリーンアップ
    logger.info("\n[6] Cleanup")
    harness.cleanup_all()
    
    logger.info("\n" + "=" * 80)
    logger.info("Benchmark completed successfully!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
