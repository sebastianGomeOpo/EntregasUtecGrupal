"""
Redis cache implementation
"""
import redis.asyncio as redis
import json
from typing import Optional, Any
from ...config import settings
from ...domain.repositories import ICacheRepository


class RedisCache(ICacheRepository):
    """Redis cache implementation"""
    
    _client: Optional[redis.Redis] = None
    
    @classmethod
    async def connect(cls):
        """Connect to Redis"""
        cls._client = await redis.from_url(
            f"redis://{settings.redis_host}:{settings.redis_port}/{settings.redis_db}",
            password=settings.redis_password if settings.redis_password else None,
            encoding="utf-8",
            decode_responses=True
        )
        print(f"✅ Connected to Redis: {settings.redis_host}:{settings.redis_port}")
    
    @classmethod
    async def disconnect(cls):
        """Disconnect from Redis"""
        if cls._client:
            await cls._client.close()
            print("❌ Disconnected from Redis")
    
    @classmethod
    def get_client(cls) -> redis.Redis:
        """Get Redis client instance"""
        if cls._client is None:
            raise RuntimeError("Redis not initialized. Call connect() first.")
        return cls._client
    
    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        client = self.get_client()
        value = await client.get(key)
        if value:
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return None
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Set value in cache with optional TTL (seconds)"""
        client = self.get_client()
        
        # Serialize value to JSON if it's not a string
        if not isinstance(value, str):
            value = json.dumps(value)
        
        if ttl:
            await client.setex(key, ttl, value)
        else:
            await client.set(key, value)
    
    async def delete(self, key: str) -> None:
        """Delete value from cache"""
        client = self.get_client()
        await client.delete(key)
    
    async def exists(self, key: str) -> bool:
        """Check if key exists in cache"""
        client = self.get_client()
        return await client.exists(key) > 0
