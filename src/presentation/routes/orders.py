"""
Orders endpoints
"""
from fastapi import APIRouter, HTTPException
from typing import Optional
from ...infrastructure.database.mongodb import MongoDB

router = APIRouter()


@router.get("/")
async def list_orders(status: Optional[str] = None, limit: int = 100):
    """List all orders with real-time updates"""
    try:
        db = MongoDB.get_database()
        
        # Build query
        query = {}
        if status:
            query['status'] = status
        
        # Get orders sorted by created_at descending
        orders_cursor = db.orders.find(query).sort('created_at', -1).limit(limit)
        orders = await orders_cursor.to_list(length=limit)
        
        # Format for frontend
        orders_list = [
            {
                "order_id": order.get('order_id'),
                "customer_name": order.get('customer_name'),
                "customer_address": order.get('customer_address'),
                "district": order.get('district'),
                "items": order.get('items', []),
                "subtotal": float(order.get('subtotal', 0)),
                "shipping_cost": float(order.get('shipping_cost', 0)),
                "tax": float(order.get('tax', 0)),
                "total": float(order.get('total', 0)),
                "status": order.get('status', 'pending_payment'),
                "created_at": order.get('created_at'),
                "date": order.get('date')
            }
            for order in orders
        ]
        
        return {
            "orders": orders_list,
            "count": len(orders_list)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{order_id}")
async def get_order(order_id: str):
    """Get order by ID"""
    try:
        db = MongoDB.get_database()
        
        order = await db.orders.find_one({"order_id": order_id})
        
        if not order:
            raise HTTPException(status_code=404, detail="Order not found")
        
        # Remove MongoDB _id
        order.pop('_id', None)
        
        return order
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/{order_id}/status")
async def update_order_status(order_id: str, status: str):
    """Update order status"""
    try:
        db = MongoDB.get_database()
        
        result = await db.orders.update_one(
            {"order_id": order_id},
            {"$set": {"status": status}}
        )
        
        if result.matched_count == 0:
            raise HTTPException(status_code=404, detail="Order not found")
        
        return {
            "message": "Order status updated successfully",
            "order_id": order_id,
            "status": status
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
