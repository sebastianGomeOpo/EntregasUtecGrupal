"""
MongoDB connection and repository implementations
"""
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from typing import Optional, List
from datetime import datetime
from ...config import settings
from ...domain.entities import Conversation, Customer, Quote, Message
from ...domain.repositories import IConversationRepository, ICustomerRepository, IQuoteRepository


class MongoDB:
    """MongoDB client wrapper"""
    
    client: Optional[AsyncIOMotorClient] = None
    database: Optional[AsyncIOMotorDatabase] = None
    
    @classmethod
    async def connect(cls):
        """Connect to MongoDB"""
        cls.client = AsyncIOMotorClient(settings.mongodb_uri)
        cls.database = cls.client[settings.mongodb_db_name]
        print(f"✅ Connected to MongoDB: {settings.mongodb_db_name}")
    
    @classmethod
    async def disconnect(cls):
        """Disconnect from MongoDB"""
        if cls.client:
            cls.client.close()
            print("❌ Disconnected from MongoDB")
    
    @classmethod
    def get_database(cls) -> AsyncIOMotorDatabase:
        """Get database instance"""
        if cls.database is None:
            raise RuntimeError("Database not initialized. Call connect() first.")
        return cls.database


class MongoConversationRepository(IConversationRepository):
    """MongoDB implementation of conversation repository"""
    
    def __init__(self):
        self.collection = MongoDB.get_database()["conversations"]
    
    async def create(self, conversation: Conversation) -> Conversation:
        """Create a new conversation"""
        conv_dict = conversation.model_dump(mode='json')
        await self.collection.insert_one(conv_dict)
        return conversation
    
    async def get_by_id(self, conversation_id: str) -> Optional[Conversation]:
        """Get conversation by ID"""
        doc = await self.collection.find_one({"id": conversation_id})
        if doc:
            doc.pop('_id', None)
            return Conversation(**doc)
        return None
    
    async def update(self, conversation: Conversation) -> Conversation:
        """Update existing conversation"""
        conversation.updated_at = datetime.utcnow()
        conv_dict = conversation.model_dump(mode='json')
        conv_dict.pop('_id', None)
        
        await self.collection.update_one(
            {"id": conversation.id},
            {"$set": conv_dict}
        )
        return conversation
    
    async def add_message(self, conversation_id: str, message: Message) -> None:
        """Add message to conversation"""
        await self.collection.update_one(
            {"id": conversation_id},
            {
                "$push": {"messages": message.model_dump(mode='json')},
                "$set": {"updated_at": datetime.utcnow()}
            }
        )
    
    async def get_by_customer(self, customer_id: str) -> List[Conversation]:
        """Get all conversations for a customer"""
        cursor = self.collection.find({"customer_id": customer_id})
        conversations = []
        async for doc in cursor:
            doc.pop('_id', None)
            conversations.append(Conversation(**doc))
        return conversations


class MongoCustomerRepository(ICustomerRepository):
    """MongoDB implementation of customer repository"""
    
    def __init__(self):
        self.collection = MongoDB.get_database()["customers"]
    
    async def create(self, customer: Customer) -> Customer:
        """Create a new customer"""
        cust_dict = customer.model_dump(mode='json')
        await self.collection.insert_one(cust_dict)
        return customer
    
    async def get_by_id(self, customer_id: str) -> Optional[Customer]:
        """Get customer by ID"""
        doc = await self.collection.find_one({"id": customer_id})
        if doc:
            doc.pop('_id', None)
            return Customer(**doc)
        return None
    
    async def update(self, customer: Customer) -> Customer:
        """Update existing customer"""
        customer.updated_at = datetime.utcnow()
        cust_dict = customer.model_dump(mode='json')
        cust_dict.pop('_id', None)
        
        await self.collection.update_one(
            {"id": customer.id},
            {"$set": cust_dict}
        )
        return customer
    
    async def find_by_email(self, email: str) -> Optional[Customer]:
        """Find customer by email"""
        doc = await self.collection.find_one({"email": email})
        if doc:
            doc.pop('_id', None)
            return Customer(**doc)
        return None


class MongoQuoteRepository(IQuoteRepository):
    """MongoDB implementation of quote repository"""
    
    def __init__(self):
        self.collection = MongoDB.get_database()["quotes"]
    
    async def create(self, quote: Quote) -> Quote:
        """Create a new quote"""
        quote_dict = quote.model_dump(mode='json')
        await self.collection.insert_one(quote_dict)
        return quote
    
    async def get_by_id(self, quote_id: str) -> Optional[Quote]:
        """Get quote by ID"""
        doc = await self.collection.find_one({"id": quote_id})
        if doc:
            doc.pop('_id', None)
            return Quote(**doc)
        return None
    
    async def update(self, quote: Quote) -> Quote:
        """Update existing quote"""
        quote_dict = quote.model_dump(mode='json')
        quote_dict.pop('_id', None)
        
        await self.collection.update_one(
            {"id": quote.id},
            {"$set": quote_dict}
        )
        return quote
    
    async def get_by_conversation(self, conversation_id: str) -> List[Quote]:
        """Get quotes for a conversation"""
        cursor = self.collection.find({"conversation_id": conversation_id})
        quotes = []
        async for doc in cursor:
            doc.pop('_id', None)
            quotes.append(Quote(**doc))
        return quotes
