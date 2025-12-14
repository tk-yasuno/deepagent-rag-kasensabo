"""
Selector Agent - 質問分類器
Deep Agentsハーネス用
"""

import logging
from typing import Literal

logger = logging.getLogger(__name__)


class QuestionClassifier:
    """質問の専門性粒度を判定する分類器"""
    
    def __init__(self):
        """初期化"""
        logger.info("Initializing Question Classifier")
        self.fine_keywords = self._load_fine_keywords()
        self.coarse_keywords = self._load_coarse_keywords()
        
    def _load_fine_keywords(self) -> list:
        """細かい粒度のキーワード"""
        return [
            # 数値関連
            "何メートル", "何センチ", "何ミリ", "何キロ", "何トン", "何kg", "何g",
            "何年", "何月", "何日", "何時間", "何分", "何秒",
            "何度", "何℃", "何%", "何倍", "何割", "何分の",
            "いくつ", "最低", "最大", "最小", "上限", "下限",
            
            # 具体的情報
            "規格", "仕様", "材質", "寸法", "サイズ", "直径", "幅", "高さ", "長さ", "厚さ",
            "計算式", "係数", "記号", "単位", "式", "算定",
            "測定方法", "試験方法", "手順", "頻度", "間隔",
            "JIS", "番号", "型番", "品番",
            "配合", "成分", "含有",
        ]
    
    def _load_coarse_keywords(self) -> list:
        """粗い粒度のキーワード"""
        return [
            # 概念・定義
            "とは", "について説明", "概念", "定義", "意味",
            
            # 目的・理由
            "目的", "理由", "なぜ", "背景", "経緯",
            
            # 比較・関係
            "違い", "比較", "関係", "関連", "関係性", "対比",
            
            # 全体像
            "全体", "体系", "構造", "仕組み", "プロセス", "フロー", "流れ",
            "段階", "手続き",
            
            # 原則・考え方
            "原則", "考え方", "基本", "理念", "方針",
        ]
    
    def classify(self, question: str) -> Literal["fine", "coarse"]:
        """
        質問を分類
        
        Args:
            question: 質問文
            
        Returns:
            "fine" または "coarse"
        """
        question_lower = question.lower()
        
        # スコアリング
        fine_score = sum(1 for kw in self.fine_keywords if kw in question_lower)
        coarse_score = sum(1 for kw in self.coarse_keywords if kw in question_lower)
        
        # 判定
        if fine_score > coarse_score:
            result = "fine"
        elif coarse_score > fine_score:
            result = "coarse"
        else:
            # 同点の場合は質問の長さで判定（短い→具体的、長い→抽象的）
            result = "fine" if len(question) < 30 else "coarse"
        
        logger.debug(f"Classified '{question}' as {result} (fine:{fine_score}, coarse:{coarse_score})")
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    classifier = QuestionClassifier()
    
    test_questions = [
        "堤防の天端幅は何メートルですか？",
        "河川管理とは何ですか？",
        "コンクリートの配合は？",
        "河川法の目的を説明してください",
    ]
    
    for q in test_questions:
        result = classifier.classify(q)
        print(f"{result:8s} | {q}")
