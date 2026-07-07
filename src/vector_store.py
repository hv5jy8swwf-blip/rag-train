from typing import List, Optional, Tuple

import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    connections,
    utility,
)


class VectorStore:
    def __init__(
        self,
        dim: int,
        store_type: str = "milvus",
        host: str = "localhost",
        port: str = "19530",
        collection_name: str = "rag_chunks",
        lite_db_path: str = "data/processed/milvus.db",
    ):
        self.dim = dim
        self.collection_name = collection_name
        self.store_type = store_type
        self._lite_db_path = lite_db_path
        self._client: Optional[MilvusClient] = None

        if store_type == "milvus_lite":
            self._client = MilvusClient(lite_db_path)
            self._init_collection_lite()
        else:
            connections.connect(alias="default", host=host, port=port)
            self._init_collection()

    def _init_collection(self):
        if utility.has_collection(self.collection_name):
            self.collection = Collection(self.collection_name)
            self.collection.load()
            return

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dim),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        ]
        schema = CollectionSchema(fields, description="RAG chunk vectors")
        self.collection = Collection(self.collection_name, schema)

        index_params = {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128},
        }
        self.collection.create_index("embedding", index_params)
        self.collection.load()

    def _init_collection_lite(self):
        if self._client.has_collection(self.collection_name):
            return

        schema = MilvusClient.create_schema(
            auto_id=True,
            enable_dynamic_field=False,
        )
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)

        index_params = self._client.prepare_index_params()
        index_params.add_index("embedding", metric_type="IP", index_type="IVF_FLAT", params={"nlist": 128})

        self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )

    def build(self, embeddings: np.ndarray, chunks: List[str]):
        assert embeddings.shape[0] == len(chunks)
        assert embeddings.shape[1] == self.dim

        data = [
            {"embedding": embeddings[i].tolist(), "text": chunks[i]}
            for i in range(len(chunks))
        ]

        if self.store_type == "milvus_lite":
            self._client.insert(self.collection_name, data)
        else:
            entities = [
                [embeddings[i].tolist() for i in range(len(embeddings))],
                chunks,
            ]
            self.collection.insert(entities)
            self.collection.flush()

    def search(self, query_emb: np.ndarray, top_k: int = 3) -> List[Tuple[str, float]]:
        query = query_emb.reshape(1, -1).tolist()
        search_params = {"metric_type": "IP", "params": {"nprobe": 10}}

        if self.store_type == "milvus_lite":
            results = self._client.search(
                collection_name=self.collection_name,
                data=query,
                anns_field="embedding",
                search_params=search_params,
                limit=top_k,
                output_fields=["text"],
            )
            if not results:
                return []
            return [(hit["entity"]["text"], hit["distance"]) for hit in results[0]]
        else:
            results = self.collection.search(
                data=query,
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                output_fields=["text"],
            )
            if not results:
                return []
            return [(hit.entity.get("text"), hit.score) for hit in results[0]]

    def save(self, path: str):
        pass

    def load(self, path: str):
        pass

    def close(self):
        if self.store_type == "milvus_lite":
            if self._client:
                try:
                    self._client.close()
                except Exception:
                    pass
        else:
            if hasattr(self, "collection"):
                try:
                    self.collection.release()
                except Exception:
                    pass
            connections.disconnect("default")
