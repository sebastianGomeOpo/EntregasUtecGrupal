"""
Health check endpoints
"""
from fastapi import APIRouter
from datetime import datetime

router = APIRouter()


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "Sales Agent API"
    }


@router.get("/ping")
async def ping():
    """Simple ping endpoint"""
    return {"message": "pong"}


@router.get("/test-db")
async def test_database():
    """Test database connections"""
    from ...infrastructure.database.mongodb import MongoDB
    from ...infrastructure.cache.redis_cache import RedisCache
    
    results = {
        "mongodb": "unknown",
        "redis": "unknown"
    }
    
    try:
        db = MongoDB.get_database()
        results["mongodb"] = "connected" if db else "disconnected"
    except Exception as e:
        results["mongodb"] = f"error: {str(e)}"
    
    try:
        client = RedisCache.get_client()
        await client.ping()
        results["redis"] = "connected"
    except Exception as e:
        results["redis"] = f"error: {str(e)}"
    
    return results
