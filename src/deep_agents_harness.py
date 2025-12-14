"""
Deep Agents Harness - RAGシステム統合ハーネス
複数のRAGエージェントを協調動作させるハーネス実装
"""

import logging
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import time
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class AgentType(Enum):
    """エージェントタイプ"""
    SELECTOR = "selector"
    NAIVE_RAG = "naive_rag"
    COLBERT_RAG = "colbert_rag"
    GENERATOR = "generator"
    VALIDATOR = "validator"


@dataclass
class AgentRequest:
    """エージェントリクエスト"""
    query: str
    context: Dict = None
    metadata: Dict = None


@dataclass
class AgentResponse:
    """エージェントレスポンス"""
    success: bool
    data: any
    confidence: float
    agent_type: AgentType
    execution_time_ms: float
    metadata: Dict = None


class BaseAgent:
    """ベースエージェントクラス"""
    
    def __init__(self, agent_type: AgentType, config: Dict = None):
        self.agent_type = agent_type
        self.config = config or {}
        self.initialized = False
        
    def initialize(self):
        """エージェント初期化"""
        logger.info(f"Initializing {self.agent_type.value} agent...")
        self.initialized = True
        
    def execute(self, request: AgentRequest) -> AgentResponse:
        """エージェント実行（サブクラスで実装）"""
        raise NotImplementedError
        
    def cleanup(self):
        """クリーンアップ"""
        logger.info(f"Cleaning up {self.agent_type.value} agent...")


class SelectorAgent(BaseAgent):
    """セレクターエージェント - 質問を分類してRAGシステムを選択"""
    
    def __init__(self, config: Dict = None):
        super().__init__(AgentType.SELECTOR, config)
        self.classifier = None
        
    def initialize(self):
        super().initialize()
        from selector_agent import QuestionClassifier
        self.classifier = QuestionClassifier()
        logger.info("✓ Selector Agent initialized")
        
    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()
        
        try:
            # 質問の粒度を判定
            granularity = self.classifier.classify(request.query)
            
            # RAGシステム選択
            if granularity == "fine":
                selected_system = "colbert_rag"
                confidence = 0.85
            else:
                selected_system = "naive_rag"
                confidence = 0.90
            
            execution_time = (time.time() - start_time) * 1000
            
            return AgentResponse(
                success=True,
                data={
                    "granularity": granularity,
                    "selected_system": selected_system,
                },
                confidence=confidence,
                agent_type=self.agent_type,
                execution_time_ms=execution_time,
                metadata={"question": request.query}
            )
            
        except Exception as e:
            logger.error(f"Selector agent error: {e}")
            return AgentResponse(
                success=False,
                data=None,
                confidence=0.0,
                agent_type=self.agent_type,
                execution_time_ms=(time.time() - start_time) * 1000,
                metadata={"error": str(e)}
            )


class RAGAgent(BaseAgent):
    """RAGエージェント - 文書検索を実行"""
    
    def __init__(self, rag_type: str, config: Dict = None):
        agent_type = AgentType.NAIVE_RAG if rag_type == "naive" else AgentType.COLBERT_RAG
        super().__init__(agent_type, config)
        self.rag_type = rag_type
        self.rag_system = None
        
    def initialize(self):
        super().initialize()
        
        if self.rag_type == "naive":
            from naive_rag import NaiveRAG
            from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, NAIVE_MODEL
            
            self.rag_system = NaiveRAG(model_name=NAIVE_MODEL)
            self.rag_system.load_documents(
                data_dir=DATA_DIR,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                sample_ratio=1.0
            )
            self.rag_system.build_index()
            
        else:  # colbert
            from colbert_rag import ColBERTRAG
            from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, COLBERT_MODEL, COLBERT_SAMPLE_RATIO
            
            self.rag_system = ColBERTRAG(model_name=COLBERT_MODEL)
            self.rag_system.load_documents(
                data_dir=DATA_DIR,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                sample_ratio=COLBERT_SAMPLE_RATIO
            )
            self.rag_system.build_index()
            
        logger.info(f"✓ {self.rag_type.upper()} RAG Agent initialized")
        
    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()
        
        try:
            top_k = request.context.get("top_k", 5) if request.context else 5
            results = self.rag_system.search(request.query, top_k=top_k)
            
            # 信頼度計算（平均スコア）
            confidence = sum(score for _, score, _ in results) / len(results) if results else 0.0
            
            execution_time = (time.time() - start_time) * 1000
            
            return AgentResponse(
                success=True,
                data={"results": results},
                confidence=confidence,
                agent_type=self.agent_type,
                execution_time_ms=execution_time,
                metadata={"num_results": len(results)}
            )
            
        except Exception as e:
            logger.error(f"RAG agent error: {e}")
            return AgentResponse(
                success=False,
                data=None,
                confidence=0.0,
                agent_type=self.agent_type,
                execution_time_ms=(time.time() - start_time) * 1000,
                metadata={"error": str(e)}
            )


class DeepAgentsHarness:
    """
    Deep Agentsハーネス
    複数のエージェントを協調動作させ、最適なRAG検索を実行
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.agents: Dict[str, BaseAgent] = {}
        self.execution_history: List[Dict] = []
        
    def register_agent(self, name: str, agent: BaseAgent):
        """エージェント登録"""
        self.agents[name] = agent
        logger.info(f"Registered agent: {name}")
        
    def initialize_all(self):
        """全エージェント初期化"""
        logger.info("Initializing all agents...")
        for name, agent in self.agents.items():
            agent.initialize()
        logger.info("✓ All agents initialized")
        
    def execute_pipeline(self, query: str, context: Dict = None) -> Dict:
        """
        パイプライン実行
        
        Args:
            query: ユーザークエリ
            context: コンテキスト情報
            
        Returns:
            実行結果の辞書
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"Executing pipeline for query: {query}")
        logger.info(f"{'='*80}")
        
        pipeline_start = time.time()
        results = {
            "query": query,
            "stages": [],
            "final_answer": None,
            "total_time_ms": 0.0,
        }
        
        # Stage 1: セレクターで質問分類
        selector_request = AgentRequest(query=query, context=context)
        selector_response = self.agents["selector"].execute(selector_request)
        
        results["stages"].append({
            "stage": "selector",
            "response": selector_response,
        })
        
        if not selector_response.success:
            logger.error("Selector failed")
            results["error"] = "Selector failed"
            return results
        
        # Stage 2: 選択されたRAGシステムで検索
        selected_system = selector_response.data["selected_system"]
        logger.info(f"Selected RAG system: {selected_system}")
        
        rag_request = AgentRequest(query=query, context=context)
        rag_response = self.agents[selected_system].execute(rag_request)
        
        results["stages"].append({
            "stage": "rag_retrieval",
            "system": selected_system,
            "response": rag_response,
        })
        
        if not rag_response.success:
            logger.error(f"{selected_system} failed")
            results["error"] = f"{selected_system} failed"
            return results
        
        # Stage 3: 結果の整形
        retrieved_docs = rag_response.data["results"]
        results["final_answer"] = {
            "selected_system": selected_system,
            "granularity": selector_response.data["granularity"],
            "retrieved_documents": retrieved_docs,
            "selector_confidence": selector_response.confidence,
            "retrieval_confidence": rag_response.confidence,
        }
        
        results["total_time_ms"] = (time.time() - pipeline_start) * 1000
        
        # 実行履歴に保存
        self.execution_history.append(results)
        
        logger.info(f"✓ Pipeline completed in {results['total_time_ms']:.2f}ms")
        
        return results
    
    def get_statistics(self) -> Dict:
        """実行統計取得"""
        if not self.execution_history:
            return {"message": "No execution history"}
        
        total_executions = len(self.execution_history)
        avg_time = sum(r["total_time_ms"] for r in self.execution_history) / total_executions
        
        system_usage = {}
        for result in self.execution_history:
            if result.get("final_answer"):
                system = result["final_answer"]["selected_system"]
                system_usage[system] = system_usage.get(system, 0) + 1
        
        return {
            "total_executions": total_executions,
            "average_time_ms": avg_time,
            "system_usage": system_usage,
        }
    
    def cleanup_all(self):
        """全エージェントクリーンアップ"""
        logger.info("Cleaning up all agents...")
        for name, agent in self.agents.items():
            agent.cleanup()
        logger.info("✓ All agents cleaned up")


def create_default_harness() -> DeepAgentsHarness:
    """デフォルトハーネスを作成"""
    from config import HARNESS_CONFIG
    
    harness = DeepAgentsHarness(config=HARNESS_CONFIG)
    
    # エージェント登録
    harness.register_agent("selector", SelectorAgent())
    harness.register_agent("naive_rag", RAGAgent("naive"))
    harness.register_agent("colbert_rag", RAGAgent("colbert"))
    
    return harness


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
    
    # ハーネス作成
    harness = create_default_harness()
    harness.initialize_all()
    
    # テストクエリ
    test_queries = [
        "堤防の天端幅は何メートルですか？",
        "河川管理とは何ですか？",
    ]
    
    for query in test_queries:
        result = harness.execute_pipeline(query)
        print(f"\nQuery: {query}")
        print(f"Selected: {result['final_answer']['selected_system']}")
        print(f"Time: {result['total_time_ms']:.2f}ms")
    
    # 統計表示
    print(f"\n{harness.get_statistics()}")
    
    harness.cleanup_all()
