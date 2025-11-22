"""
FastAPI application setup and configuration
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from ..config import settings
from ..infrastructure.database.mongodb import MongoDB
from ..infrastructure.cache.redis_cache import RedisCache
from ..infrastructure.vectorstore.pinecone_store import PineconeStore
from .routes import chat, products, health, download, orders


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    print("🚀 Starting Sales Agent API...")
    
    # Connect to databases
    await MongoDB.connect()
    await RedisCache.connect()
    await PineconeStore.initialize()
    
    print("✅ All services initialized successfully")
    
    yield
    
    # Shutdown
    print("🛑 Shutting down Sales Agent API...")
    await MongoDB.disconnect()
    await RedisCache.disconnect()
    print("✅ All services stopped gracefully")


def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    
    app = FastAPI(
        title="Sales Agent API",
        description="Agente de ventas digital con IA",
        version="1.0.0",
        lifespan=lifespan
    )
    
    # Configure CORS (must be before routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Allow all origins in development
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
        max_age=3600,
    )
    
    # Include routers
    app.include_router(health.router, prefix="/api", tags=["Health"])
    app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])
    app.include_router(products.router, prefix="/api/products", tags=["Products"])
    app.include_router(orders.router, prefix="/api/orders", tags=["Orders"])
    app.include_router(download.router, prefix="/api/download", tags=["Download"])
    
    @app.get("/")
    async def root():
        return {
            "message": "Sales Agent API",
            "version": "1.0.0",
            "status": "running"
        }
    
    return app
