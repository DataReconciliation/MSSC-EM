"""
RAG信息增强模块
该模块利用RAG技术对原始元组挖掘隐含语义来增强元组表示
包含四个主要组件：
1. 关系解析（Relation Parsing）
2. 知识检索（Knowledge Retrieval）
3. 生成模型（Generation Model）
4. 过滤与验证（Filtering & Validation）
"""

import os
import re
import json
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional

from transformers import BertTokenizer, BertModel
from sentence_transformers import SentenceTransformer

# faiss是可选的，如果不可用则使用numpy进行相似度计算
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logging.warning("faiss未安装，将使用numpy进行相似度计算（速度较慢）")


class RelationParser:
    """
    关系解析组件：从元组中提取实体、属性和关系信息
    """
    def __init__(self):
        self.patterns = {
            'entity': re.compile(r'VAL\s+([^COL]+?)(?=\s+COL|\s*$)', re.IGNORECASE),
            'attribute': re.compile(r'COL\s+([^VAL]+?)(?=\s+VAL)', re.IGNORECASE),
            'value': re.compile(r'VAL\s+([^COL]+?)(?=\s+COL|\s*$)', re.IGNORECASE),
        }

    def parse_tuple(self, tuple_text: str) -> Dict:
        """
        解析元组文本，提取实体、属性和值

        Args:
            tuple_text: 元组文本，格式如 "COL name VAL Apple COL price VAL 99"

        Returns:
            包含实体、属性和值的字典
        """
        # 提取 COL/VAL 段
        col_matches = list(re.finditer(r'COL\s+(.+?)(?=\s+VAL)', tuple_text, flags=re.IGNORECASE))
        val_matches = list(re.finditer(r'VAL\s+(.+?)(?=\s+COL|\s*$)', tuple_text, flags=re.IGNORECASE))

        # 匹配 COL 和 VAL
        pairs: List[Tuple[str, str]] = []
        for i in range(min(len(col_matches), len(val_matches))):
            attr = col_matches[i].group(1).strip()
            val = val_matches[i].group(1).strip()
            if attr or val:
                pairs.append((attr, val))

        # 提取实体关键词（经验规则：短值更像实体）
        entities: List[str] = []
        for _, val in pairs:
            if val and len(val.split()) <= 5:
                entities.append(val)

        return {
            "attributes": [a for a, _ in pairs],
            "values": [v for _, v in pairs],
            "pairs": pairs,
            "entities": entities[:3],  # 取前3个作为主要实体（与原逻辑一致）
            "full_text": tuple_text
        }

    def extract_relations(self, tuple_a: Dict, tuple_b: Dict) -> List[str]:
        """
        从两个元组中提取潜在关系
        """
        relations = []

        # 查找共同的属性
        common_attrs = set(tuple_a.get('attributes', [])) & set(tuple_b.get('attributes', []))
        if common_attrs:
            relations.append(f"共享属性: {', '.join(common_attrs)}")

        # 查找相似的实体
        entities_a = set(tuple_a.get('entities', []))
        entities_b = set(tuple_b.get('entities', []))
        common_entities = entities_a & entities_b
        if common_entities:
            relations.append(f"共同实体: {', '.join(common_entities)}")

        # 提取语义关系（简单规则）
        if len(tuple_a.get('entities', [])) > 0 and len(tuple_b.get('entities', [])) > 0:
            relations.append(f"实体关系: {tuple_a['entities'][0]} <-> {tuple_b['entities'][0]}")

        return relations


class KnowledgeRetriever:
    """
    知识检索组件：基于提取的信息检索相关知识
    """
    def __init__(self,
                 embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 knowledge_base_path: Optional[str] = None,
                 use_faiss: bool = True):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.use_faiss = bool(use_faiss and FAISS_AVAILABLE)

        self.knowledge_base: List[Dict] = []
        self.knowledge_embeddings = None
        self.faiss_index = None

        if knowledge_base_path and os.path.exists(knowledge_base_path):
            self.load_knowledge_base(knowledge_base_path)
        else:
            # 初始化空知识库
            self._build_index()

    def load_knowledge_base(self, path: str):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                self.knowledge_base = json.load(f)
            logging.info(f"加载知识库: {len(self.knowledge_base)} 条记录")
            self._build_index()
        except Exception as e:
            logging.warning(f"无法加载知识库 {path}: {e}")
            self.knowledge_base = []
            self.knowledge_embeddings = None
            self.faiss_index = None

    def _build_index(self):
        if len(self.knowledge_base) == 0:
            self.knowledge_embeddings = None
            self.faiss_index = None
            return

        texts = [
            kb['text'] if isinstance(kb, dict) and 'text' in kb else str(kb)
            for kb in self.knowledge_base
        ]

        self.knowledge_embeddings = self.embedding_model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )

        if self.use_faiss and self.knowledge_embeddings is not None:
            dimension = int(self.knowledge_embeddings.shape[1])
            self.faiss_index = faiss.IndexFlatL2(dimension)
            self.faiss_index.add(self.knowledge_embeddings.astype('float32'))
            logging.info(f"构建FAISS索引: {dimension}维, {len(self.knowledge_base)}条记录")

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        if len(self.knowledge_base) == 0 or self.knowledge_embeddings is None:
            return []

        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)[0]

        # FAISS 检索
        if self.use_faiss and self.faiss_index is not None:
            q = query_embedding.reshape(1, -1).astype('float32')
            distances, indices = self.faiss_index.search(q, top_k)

            results = []
            for idx, dist in zip(indices[0], distances[0]):
                if 0 <= idx < len(self.knowledge_base):
                    kb_item = self.knowledge_base[idx]
                    text = kb_item['text'] if isinstance(kb_item, dict) and 'text' in kb_item else str(kb_item)
                    metadata = kb_item.get('metadata', {}) if isinstance(kb_item, dict) else {}
                    results.append({
                        'text': text,
                        'score': float(1.0 / (1.0 + dist)),
                        'metadata': metadata
                    })
            return results

        # 余弦相似度检索（numpy）
        denom = (np.linalg.norm(self.knowledge_embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-12)
        similarities = np.dot(self.knowledge_embeddings, query_embedding) / denom
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            kb_item = self.knowledge_base[idx]
            text = kb_item['text'] if isinstance(kb_item, dict) and 'text' in kb_item else str(kb_item)
            metadata = kb_item.get('metadata', {}) if isinstance(kb_item, dict) else {}
            results.append({
                'text': text,
                'score': float(similarities[idx]),
                'metadata': metadata
            })
        return results

    def add_knowledge(self, knowledge_items: List):
        for item in knowledge_items:
            if isinstance(item, str):
                self.knowledge_base.append({'text': item, 'metadata': {}})
            else:
                self.knowledge_base.append(item)
        self._build_index()


class GenerationModel:
    """
    生成模型组件：使用检索到的知识生成增强的元组表示
    """
    def __init__(self, model_name: str = 'bert-base-uncased', max_length: int = 512):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.eval()
        self.max_length = max_length

    def generate_enhanced_representation(self,
                                         original_tuple: str,
                                         retrieved_knowledge: List[Dict],
                                         relations: List[str]) -> str:
        enhanced_parts = [original_tuple]

        # 添加关系信息
        if relations:
            relations_text = " | ".join(relations)
            enhanced_parts.append(f"[关系: {relations_text}]")

        # 添加检索到的知识
        if retrieved_knowledge:
            knowledge_texts = [kb['text'] for kb in retrieved_knowledge[:2]]
            knowledge_str = " | ".join(knowledge_texts)
            enhanced_parts.append(f"[知识: {knowledge_str}]")

        enhanced_tuple = " ".join(enhanced_parts)

        # 截断
        tokens = self.tokenizer.encode(
            enhanced_tuple,
            max_length=self.max_length,
            truncation=True,
            add_special_tokens=False
        )
        enhanced_tuple = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return enhanced_tuple

    def generate_semantic_description(self, tuple_info: Dict) -> str:
        descriptions = []

        if tuple_info.get('entities'):
            descriptions.append(f"实体: {', '.join(tuple_info['entities'])}")

        if tuple_info.get('pairs'):
            key_pairs = tuple_info['pairs'][:3]
            pair_descriptions = [f"{attr}={val}" for attr, val in key_pairs]
            descriptions.append(f"属性: {', '.join(pair_descriptions)}")

        return " | ".join(descriptions) if descriptions else tuple_info.get('full_text', '')


class FilterAndValidator:
    """
    过滤与验证组件：过滤和验证生成的内容
    """
    def __init__(self, min_similarity: float = 0.3, max_length_ratio: float = 2.0):
        self.min_similarity = float(min_similarity)
        self.max_length_ratio = float(max_length_ratio)
        self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    def filter_knowledge(self, retrieved_knowledge: List[Dict]) -> List[Dict]:
        return [kb for kb in retrieved_knowledge if kb.get('score', 0.0) >= self.min_similarity]

    def validate_enhanced_tuple(self, original: str, enhanced: str) -> Tuple[bool, float]:
        length_ratio = (len(enhanced) / len(original)) if len(original) > 0 else 1.0
        if length_ratio > self.max_length_ratio:
            return False, 0.0

        embeddings = self.embedding_model.encode([original, enhanced])
        sim = float(np.dot(embeddings[0], embeddings[1]) /
                    (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]) + 1e-12))

        return sim >= self.min_similarity, sim

    def clean_enhanced_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\[关系:.*?\]\s*\[关系:', '[关系:', text)
        text = re.sub(r'\[知识:.*?\]\s*\[知识:', '[知识:', text)
        return text.strip()


class RAGEnhancer:
    """
    RAG信息增强器：整合四个组件，对元组进行增强
    """
    def __init__(self,
                 knowledge_base_path: Optional[str] = None,
                 use_rag: bool = True,
                 top_k: int = 3,
                 min_similarity: float = 0.3):
        self.use_rag = bool(use_rag)
        self.top_k = int(top_k)

        if self.use_rag:
            self.relation_parser = RelationParser()
            self.knowledge_retriever = KnowledgeRetriever(
                knowledge_base_path=knowledge_base_path
            )
            self.generation_model = GenerationModel()
            self.filter_validator = FilterAndValidator(min_similarity=min_similarity)

            logging.info("RAG增强器初始化完成")
        else:
            logging.info("RAG增强功能已禁用")

    def enhance_tuple(self, tuple_text: str) -> str:
        if not self.use_rag:
            return tuple_text

        try:
            tuple_info = self.relation_parser.parse_tuple(tuple_text)

            query = " ".join(tuple_info['entities'][:2]) if tuple_info.get('entities') else tuple_text[:100]
            retrieved = self.knowledge_retriever.retrieve(query, top_k=self.top_k)

            filtered = self.filter_validator.filter_knowledge(retrieved)

            relations = []  # 单个元组无法提取关系
            enhanced = self.generation_model.generate_enhanced_representation(tuple_text, filtered, relations)

            is_valid, similarity = self.filter_validator.validate_enhanced_tuple(tuple_text, enhanced)
            if is_valid:
                return self.filter_validator.clean_enhanced_text(enhanced)

            logging.debug(f"增强验证失败，相似度: {similarity:.3f}")
            return tuple_text

        except Exception as e:
            logging.warning(f"RAG增强失败: {e}, 返回原始文本")
            return tuple_text

    def enhance_tuple_pair(self, tuple_a: str, tuple_b: str) -> Tuple[str, str]:
        if not self.use_rag:
            return tuple_a, tuple_b

        try:
            info_a = self.relation_parser.parse_tuple(tuple_a)
            info_b = self.relation_parser.parse_tuple(tuple_b)
            relations = self.relation_parser.extract_relations(info_a, info_b)

            query_a = " ".join(info_a['entities'][:2]) if info_a.get('entities') else tuple_a[:100]
            query_b = " ".join(info_b['entities'][:2]) if info_b.get('entities') else tuple_b[:100]

            knowledge_a = self.knowledge_retriever.retrieve(query_a, top_k=self.top_k)
            knowledge_b = self.knowledge_retriever.retrieve(query_b, top_k=self.top_k)

            filtered_a = self.filter_validator.filter_knowledge(knowledge_a)
            filtered_b = self.filter_validator.filter_knowledge(knowledge_b)

            enhanced_a = self.generation_model.generate_enhanced_representation(tuple_a, filtered_a, relations)
            enhanced_b = self.generation_model.generate_enhanced_representation(tuple_b, filtered_b, relations)

            valid_a, _ = self.filter_validator.validate_enhanced_tuple(tuple_a, enhanced_a)
            valid_b, _ = self.filter_validator.validate_enhanced_tuple(tuple_b, enhanced_b)

            enhanced_a = self.filter_validator.clean_enhanced_text(enhanced_a) if valid_a else tuple_a
            enhanced_b = self.filter_validator.clean_enhanced_text(enhanced_b) if valid_b else tuple_b

            return enhanced_a, enhanced_b

        except Exception as e:
            logging.warning(f"RAG增强失败: {e}, 返回原始文本")
            return tuple_a, tuple_b

    def build_knowledge_base_from_tables(self, tableA_path: str, tableB_path: str):
        if not self.use_rag:
            return

        knowledge_items = []

        for table_path in [tableA_path, tableB_path]:
            if os.path.exists(table_path):
                try:
                    import csv
                    with open(table_path, 'r', encoding='utf-8') as f:
                        reader = csv.reader(f)
                        headers = next(reader, None)
                        for row in reader:
                            if headers and len(row) > 1:
                                knowledge_text = " ".join([
                                    f"{headers[i] if i < len(headers) else 'attr'}: {row[i]}"
                                    for i in range(1, min(len(row), len(headers)))
                                ])
                                knowledge_items.append({
                                    'text': knowledge_text,
                                    'metadata': {'source': table_path, 'row': len(knowledge_items)}
                                })
                except Exception as e:
                    logging.warning(f"读取表格 {table_path} 失败: {e}")

        if knowledge_items:
            self.knowledge_retriever.add_knowledge(knowledge_items)
            logging.info(f"从表格构建知识库: {len(knowledge_items)} 条记录")

