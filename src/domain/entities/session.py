"""
Session entity for tracking active shopping context
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime


class SessionProduct(BaseModel):
    """Product in session"""
    product_id: str
    product_name: str
    quantity: int
    price: float


class ShoppingSession(BaseModel):
    """Shopping session entity"""
    conversation_id: str
    products: List[SessionProduct] = []
    customer_name: Optional[str] = None
    customer_address: Optional[str] = None
    district: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    quote_id: Optional[str] = None
    subtotal: float = 0.0
    shipping_cost: float = 0.0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
