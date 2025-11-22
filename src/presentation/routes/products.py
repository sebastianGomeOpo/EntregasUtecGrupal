"""
Products endpoints
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime
import uuid

from ...infrastructure.repositories.product_repository import MongoProductRepository
from ...infrastructure.vectorstore.pinecone_store import PineconeStore
from ...domain.entities import Product

router = APIRouter()


# Request/Response models
class CreateProductRequest(BaseModel):
    name: str
    description: str
    category: str
    price: float
    stock: int
    sku: str
    images: List[str] = []
    specifications: dict = {}


class UpdateProductRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    category: Optional[str] = None
    price: Optional[float] = None
    stock: Optional[int] = None
    images: Optional[List[str]] = None
    specifications: Optional[dict] = None


@router.post("/", response_model=dict)
async def create_product(request: CreateProductRequest):
    """Create a new product"""
    try:
        product_repo = MongoProductRepository()
        vectorstore = PineconeStore()
        
        # Create product
        product = Product(
            id=str(uuid.uuid4()),
            name=request.name,
            description=request.description,
            category=request.category,
            price=request.price,
            stock=request.stock,
            sku=request.sku,
            images=request.images,
            specifications=request.specifications
        )
        
        # Save to database
        await product_repo.create(product)
        
        # Index in Pinecone for RAG
        await vectorstore.upsert_product(product)
        
        return {
            "message": "Product created successfully",
            "product_id": product.id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{product_id}")
async def get_product(product_id: str):
    """Get product by ID"""
    try:
        product_repo = MongoProductRepository()
        product = await product_repo.get_by_id(product_id)
        
        if not product:
            raise HTTPException(status_code=404, detail="Product not found")
        
        return product
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/")
async def search_products(query: Optional[str] = None, category: Optional[str] = None, limit: int = 100):
    """Search products or list all"""
    try:
        product_repo = MongoProductRepository()
        
        if category:
            products = await product_repo.get_by_category(category, limit)
        elif query:
            products = await product_repo.search(query, limit)
        else:
            # Return all products for dashboard
            products = await product_repo.list_all()
        
        # Format for frontend
        products_list = [
            {
                "id": str(p.id),
                "name": p.name,
                "description": p.description,
                "price": float(p.price),
                "stock": int(p.stock),
                "category": p.category,
                "image_url": p.images[0] if p.images else None,
                "sku": p.sku
            }
            for p in products
        ]
        
        return {
            "products": products_list,
            "count": len(products_list)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/{product_id}")
async def update_product(product_id: str, request: UpdateProductRequest):
    """Update product"""
    try:
        product_repo = MongoProductRepository()
        vectorstore = PineconeStore()
        
        # Get existing product
        product = await product_repo.get_by_id(product_id)
        if not product:
            raise HTTPException(status_code=404, detail="Product not found")
        
        # Update fields
        if request.name:
            product.name = request.name
        if request.description:
            product.description = request.description
        if request.category:
            product.category = request.category
        if request.price is not None:
            product.price = request.price
        if request.stock is not None:
            product.stock = request.stock
        if request.images:
            product.images = request.images
        if request.specifications:
            product.specifications = request.specifications
        
        # Save to database
        await product_repo.update(product)
        
        # Re-index in Pinecone
        await vectorstore.upsert_product(product)
        
        return {
            "message": "Product updated successfully",
            "product_id": product.id
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{product_id}")
async def delete_product(product_id: str):
    """Delete product"""
    try:
        vectorstore = PineconeStore()
        
        # Delete from Pinecone
        await vectorstore.delete_product(product_id)
        
        return {
            "message": "Product deleted successfully",
            "product_id": product_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{product_id}/stock")
async def check_stock(product_id: str):
    """Check product stock"""
    try:
        product_repo = MongoProductRepository()
        stock = await product_repo.check_stock(product_id)
        
        return {
            "product_id": product_id,
            "stock": stock,
            "available": stock > 0
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
