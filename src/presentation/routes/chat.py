"""
Chat endpoints - WebSocket and REST
"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from pydantic import BaseModel
from typing import Optional
import json
from datetime import datetime

from ...infrastructure.database.mongodb import (
    MongoConversationRepository,
    MongoCustomerRepository
)
from ...infrastructure.repositories.product_repository import MongoProductRepository
from ...infrastructure.cache.redis_cache import RedisCache
from ...infrastructure.vectorstore.pinecone_store import PineconeStore
from ...infrastructure.agent.sales_agent import SalesAgent
from ...application.use_cases.chat_use_cases import ChatUseCases

router = APIRouter()


# Request/Response models
class StartConversationRequest(BaseModel):
    customer_id: Optional[str] = None


class SendMessageRequest(BaseModel):
    conversation_id: str
    message: str


class MessageResponse(BaseModel):
    conversation_id: str
    message: str
    status: str
    timestamp: Optional[str] = None


# Dependency injection helpers
def get_chat_use_cases() -> ChatUseCases:
    """Get chat use cases instance with dependencies"""
    conversation_repo = MongoConversationRepository()
    customer_repo = MongoCustomerRepository()
    product_repo = MongoProductRepository()
    cache_repo = RedisCache()
    vectorstore = PineconeStore()
    
    sales_agent = SalesAgent(
        product_repo=product_repo,
        vectorstore=vectorstore,
        cache_repo=cache_repo
    )
    
    return ChatUseCases(
        conversation_repo=conversation_repo,
        customer_repo=customer_repo,
        sales_agent=sales_agent
    )


# REST endpoints
@router.post("/start")
async def start_conversation(request: StartConversationRequest):
    """Start a new conversation"""
    try:
        use_cases = get_chat_use_cases()
        result = await use_cases.start_conversation(
            customer_id=request.customer_id
        )
        return result
    except Exception as e:
        import traceback
        error_detail = f"{str(e)}\n{traceback.format_exc()}"
        print(f"ERROR in start_conversation: {error_detail}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/message", response_model=MessageResponse)
async def send_message(request: SendMessageRequest):
    """Send a message in the conversation"""
    try:
        use_cases = get_chat_use_cases()
        result = await use_cases.send_message(
            conversation_id=request.conversation_id,
            message=request.message
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback
        error_detail = f"{str(e)}\n{traceback.format_exc()}"
        print(f"ERROR in send_message: {error_detail}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{conversation_id}")
async def get_history(conversation_id: str):
    """Get conversation history"""
    try:
        use_cases = get_chat_use_cases()
        result = await use_cases.get_conversation_history(conversation_id)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/end/{conversation_id}")
async def end_conversation(conversation_id: str):
    """End a conversation"""
    try:
        use_cases = get_chat_use_cases()
        result = await use_cases.end_conversation(conversation_id)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# WebSocket endpoint
@router.websocket("/ws/{conversation_id}")
async def websocket_chat(websocket: WebSocket, conversation_id: str):
    """WebSocket endpoint for real-time chat"""
    await websocket.accept()
    
    try:
        use_cases = get_chat_use_cases()
        
        # Send connection confirmation
        await websocket.send_json({
            "type": "connection",
            "conversation_id": conversation_id,
            "message": "Connected to chat",
            "timestamp": datetime.utcnow().isoformat()
        })
        
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            
            try:
                message_data = json.loads(data)
                user_message = message_data.get("message", "")
                
                if not user_message:
                    await websocket.send_json({
                        "type": "error",
                        "message": "Empty message"
                    })
                    continue
                
                # Send typing indicator
                await websocket.send_json({
                    "type": "typing",
                    "timestamp": datetime.utcnow().isoformat()
                })
                
                # Process message
                result = await use_cases.send_message(
                    conversation_id=conversation_id,
                    message=user_message
                )
                
                # Send response
                await websocket.send_json({
                    "type": "message",
                    "conversation_id": result["conversation_id"],
                    "message": result["message"],
                    "status": result["status"],
                    "timestamp": datetime.utcnow().isoformat()
                })
                
            except json.JSONDecodeError:
                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid JSON format"
                })
            except Exception as e:
                await websocket.send_json({
                    "type": "error",
                    "message": str(e)
                })
    
    except WebSocketDisconnect:
        print(f"WebSocket disconnected for conversation: {conversation_id}")
    except Exception as e:
        print(f"WebSocket error: {str(e)}")
        try:
            await websocket.send_json({
                "type": "error",
                "message": "Server error occurred"
            })
        except:
            pass
