"""
Domain entities - Core business objects
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class MessageRole(str, Enum):
    """Chat message roles"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ConversationStatus(str, Enum):
    """Conversation status states"""
    ACTIVE = "active"
    ESCALATED = "escalated"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


class IntentType(str, Enum):
    """User intent types"""
    PRODUCT_SEARCH = "product_search"
    CHECK_STOCK = "check_stock"
    GET_PRICE = "get_price"
    GET_RECOMMENDATION = "get_recommendation"
    GENERATE_QUOTE = "generate_quote"
    GENERAL_INQUIRY = "general_inquiry"
    ESCALATE_HUMAN = "escalate_human"
    UNKNOWN = "unknown"


class Message(BaseModel):
    """Chat message entity"""
    id: str
    conversation_id: str
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Optional[Dict[str, Any]] = None


class Product(BaseModel):
    """Product entity"""
    id: str
    name: str
    description: str
    category: str
    price: float
    stock: int
    sku: str
    images: List[str] = []
    specifications: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}


class Customer(BaseModel):
    """Customer entity"""
    id: Optional[str] = None
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    preferences: Dict[str, Any] = {}
    purchase_history: List[str] = []
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class QuoteItem(BaseModel):
    """Quote item entity"""
    product_id: str
    product_name: str
    quantity: int
    unit_price: float
    subtotal: float
    discount: float = 0.0


class Quote(BaseModel):
    """Quote entity"""
    id: str
    conversation_id: str
    customer_id: Optional[str] = None
    items: List[QuoteItem]
    subtotal: float
    discount: float = 0.0
    tax: float = 0.0
    total: float
    status: str = "pending"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    notes: Optional[str] = None


class Conversation(BaseModel):
    """Conversation entity"""
    id: str
    customer_id: Optional[str] = None
    status: ConversationStatus
    messages: List[Message] = []
    intent: Optional[IntentType] = None
    context: Dict[str, Any] = {}
    started_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    ended_at: Optional[datetime] = None
    
    class Config:
        use_enum_values = True
