"""
Repository interfaces - Domain contracts for data access
"""
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from .entities import Conversation, Customer, Product, Quote, Message


class IConversationRepository(ABC):
    """Interface for conversation data access"""
    
    @abstractmethod
    async def create(self, conversation: Conversation) -> Conversation:
        """Create a new conversation"""
        pass
    
    @abstractmethod
    async def get_by_id(self, conversation_id: str) -> Optional[Conversation]:
        """Get conversation by ID"""
        pass
    
    @abstractmethod
    async def update(self, conversation: Conversation) -> Conversation:
        """Update existing conversation"""
        pass
    
    @abstractmethod
    async def add_message(self, conversation_id: str, message: Message) -> None:
        """Add message to conversation"""
        pass
    
    @abstractmethod
    async def get_by_customer(self, customer_id: str) -> List[Conversation]:
        """Get all conversations for a customer"""
        pass


class ICustomerRepository(ABC):
    """Interface for customer data access"""
    
    @abstractmethod
    async def create(self, customer: Customer) -> Customer:
        """Create a new customer"""
        pass
    
    @abstractmethod
    async def get_by_id(self, customer_id: str) -> Optional[Customer]:
        """Get customer by ID"""
        pass
    
    @abstractmethod
    async def update(self, customer: Customer) -> Customer:
        """Update existing customer"""
        pass
    
    @abstractmethod
    async def find_by_email(self, email: str) -> Optional[Customer]:
        """Find customer by email"""
        pass


class IProductRepository(ABC):
    """Interface for product data access"""
    
    @abstractmethod
    async def get_by_id(self, product_id: str) -> Optional[Product]:
        """Get product by ID"""
        pass
    
    @abstractmethod
    async def search(self, query: str, limit: int = 10) -> List[Product]:
        """Search products"""
        pass
    
    @abstractmethod
    async def check_stock(self, product_id: str) -> int:
        """Check product stock"""
        pass
    
    @abstractmethod
    async def get_price(self, product_id: str) -> float:
        """Get product price"""
        pass
    
    @abstractmethod
    async def get_by_category(self, category: str, limit: int = 10) -> List[Product]:
        """Get products by category"""
        pass


class IQuoteRepository(ABC):
    """Interface for quote data access"""
    
    @abstractmethod
    async def create(self, quote: Quote) -> Quote:
        """Create a new quote"""
        pass
    
    @abstractmethod
    async def get_by_id(self, quote_id: str) -> Optional[Quote]:
        """Get quote by ID"""
        pass
    
    @abstractmethod
    async def update(self, quote: Quote) -> Quote:
        """Update existing quote"""
        pass
    
    @abstractmethod
    async def get_by_conversation(self, conversation_id: str) -> List[Quote]:
        """Get quotes for a conversation"""
        pass


class IVectorStoreRepository(ABC):
    """Interface for vector store (RAG) operations"""
    
    @abstractmethod
    async def search_products(
        self, 
        query: str, 
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search products using semantic search"""
        pass
    
    @abstractmethod
    async def upsert_product(self, product: Product) -> None:
        """Add or update product in vector store"""
        pass
    
    @abstractmethod
    async def delete_product(self, product_id: str) -> None:
        """Delete product from vector store"""
        pass


class ICacheRepository(ABC):
    """Interface for caching operations"""
    
    @abstractmethod
    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        pass
    
    @abstractmethod
    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Set value in cache with optional TTL"""
        pass
    
    @abstractmethod
    async def delete(self, key: str) -> None:
        """Delete value from cache"""
        pass
    
    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if key exists in cache"""
        pass
