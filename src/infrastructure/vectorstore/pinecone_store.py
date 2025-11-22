"""
Pinecone vector store implementation for RAG
"""
from pinecone import Pinecone, ServerlessSpec
from typing import List, Optional, Dict, Any
from langchain_openai import OpenAIEmbeddings
from ...config import settings
from ...domain.repositories import IVectorStoreRepository
from ...domain.entities import Product


class PineconeStore(IVectorStoreRepository):
    """Pinecone vector store for semantic product search"""
    
    _client: Optional[Pinecone] = None
    _index = None
    _embeddings: Optional[OpenAIEmbeddings] = None
    
    @classmethod
    async def initialize(cls):
        """Initialize Pinecone connection"""
        cls._client = Pinecone(api_key=settings.pinecone_api_key)
        
        # Initialize OpenAI embeddings
        cls._embeddings = OpenAIEmbeddings(
            api_key=settings.openai_api_key
        )
        
        # Create index if it doesn't exist
        index_name = settings.pinecone_index_name
        existing_indexes = cls._client.list_indexes()
        
        # Extract index names from IndexList object
        index_names = [idx['name'] for idx in existing_indexes]
        
        if index_name not in index_names:
            cls._client.create_index(
                name=index_name,
                dimension=1536,  # OpenAI embeddings dimension
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region=settings.pinecone_environment
                )
            )
            print(f"✅ Created Pinecone index: {index_name}")
        
        cls._index = cls._client.Index(index_name)
        print(f"✅ Connected to Pinecone index: {index_name}")
    
    @classmethod
    def get_embeddings(cls) -> OpenAIEmbeddings:
        """Get embeddings instance"""
        if cls._embeddings is None:
            raise RuntimeError("Embeddings not initialized. Call initialize() first.")
        return cls._embeddings
    
    @classmethod
    def get_index(cls):
        """Get Pinecone index instance"""
        if cls._index is None:
            raise RuntimeError("Pinecone not initialized. Call initialize() first.")
        return cls._index
    
    async def search_products(
        self, 
        query: str, 
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search products using semantic search"""
        embeddings = self.get_embeddings()
        index = self.get_index()
        
        # Generate embedding for query
        query_embedding = await embeddings.aembed_query(query)
        
        # Search in Pinecone
        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=filters
        )
        
        # Format results
        products = []
        for match in results.matches:
            product_data = {
                "id": match.id,
                "score": match.score,
                **match.metadata
            }
            products.append(product_data)
        
        return products
    
    async def upsert_product(self, product: Product) -> None:
        """Add or update product in vector store"""
        embeddings = self.get_embeddings()
        index = self.get_index()
        
        # Create text representation of product for embedding
        product_text = f"""
        {product.name}
        {product.description}
        Categoría: {product.category}
        SKU: {product.sku}
        Precio: ${product.price}
        Stock: {product.stock}
        """
        
        # Generate embedding
        embedding = await embeddings.aembed_query(product_text)
        
        # Prepare metadata
        metadata = {
            "name": product.name,
            "description": product.description,
            "category": product.category,
            "price": product.price,
            "stock": product.stock,
            "sku": product.sku,
            "images": product.images[:3] if product.images else [],  # Limit to 3 images
        }
        
        # Upsert to Pinecone
        index.upsert(vectors=[{
            "id": product.id,
            "values": embedding,
            "metadata": metadata
        }])
    
    async def delete_product(self, product_id: str) -> None:
        """Delete product from vector store"""
        index = self.get_index()
        index.delete(ids=[product_id])
