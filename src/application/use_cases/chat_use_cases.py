"""
Chat use cases - Business logic for chat operations
"""
from typing import Dict, Any, Optional
from datetime import datetime
import uuid
from ...domain.entities import (
    Conversation,
    Message,
    MessageRole,
    ConversationStatus,
    Customer
)
from ...domain.repositories import (
    IConversationRepository,
    ICustomerRepository
)
from ...infrastructure.agent.sales_agent import SalesAgent


class ChatUseCases:
    """Use cases for chat operations"""
    
    def __init__(
        self,
        conversation_repo: IConversationRepository,
        customer_repo: ICustomerRepository,
        sales_agent: SalesAgent
    ):
        self.conversation_repo = conversation_repo
        self.customer_repo = customer_repo
        self.sales_agent = sales_agent
    
    async def start_conversation(
        self,
        customer_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Start a new conversation"""
        
        # Create conversation
        conversation = Conversation(
            id=str(uuid.uuid4()),
            customer_id=customer_id,
            status=ConversationStatus.ACTIVE,
            messages=[],
            context={}
        )
        
        # Save conversation
        await self.conversation_repo.create(conversation)
        
        # Generate welcome message
        welcome_message = await self._generate_welcome_message(customer_id)
        
        # Save welcome message
        message = Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT,
            content=welcome_message
        )
        await self.conversation_repo.add_message(conversation.id, message)
        
        return {
            "conversation_id": conversation.id,
            "message": welcome_message,
            "status": "active"
        }
    
    async def send_message(
        self,
        conversation_id: str,
        message: str
    ) -> Dict[str, Any]:
        """Send a message in the conversation"""
        
        # Get conversation
        conversation = await self.conversation_repo.get_by_id(conversation_id)
        
        if not conversation:
            raise ValueError("Conversation not found")
        
        if conversation.status != ConversationStatus.ACTIVE:
            return {
                "error": "Conversation is not active",
                "status": conversation.status
            }
        
        # Check for negative sentiment
        is_negative = await self.sales_agent.detect_negative_sentiment(message)
        
        if is_negative:
            # Auto-escalate to human
            response = await self.sales_agent.executor.ainvoke({
                "input": "escalate_to_human",
                "chat_history": []
            })
            
            # Update conversation status
            conversation.status = ConversationStatus.ESCALATED
            await self.conversation_repo.update(conversation)
            
            return {
                "conversation_id": conversation_id,
                "message": response.get("output"),
                "status": "escalated",
                "timestamp": datetime.utcnow().isoformat()
            }
        
        # Save user message
        user_msg = Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=MessageRole.USER,
            content=message
        )
        await self.conversation_repo.add_message(conversation_id, user_msg)
        
        # Get chat history
        history = [
            {"role": msg.role, "content": msg.content}
            for msg in conversation.messages[-10:]
        ]
        
        # Process with agent
        response = await self.sales_agent.process_message(
            message=message,
            conversation_id=conversation_id,
            chat_history=history
        )
        
        # Save assistant message
        assistant_msg = Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=MessageRole.ASSISTANT,
            content=response
        )
        await self.conversation_repo.add_message(conversation_id, assistant_msg)
        
        # Check if escalation happened
        if "CONVERSACIÓN ESCALADA" in response:
            conversation.status = ConversationStatus.ESCALATED
            await self.conversation_repo.update(conversation)
            status = "escalated"
        else:
            status = "active"
        
        return {
            "conversation_id": conversation_id,
            "message": response,
            "status": status,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    async def get_conversation_history(
        self,
        conversation_id: str
    ) -> Dict[str, Any]:
        """Get conversation history"""
        
        conversation = await self.conversation_repo.get_by_id(conversation_id)
        
        if not conversation:
            raise ValueError("Conversation not found")
        
        return {
            "conversation_id": conversation.id,
            "status": conversation.status,
            "started_at": conversation.started_at,
            "messages": [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp
                }
                for msg in conversation.messages
            ]
        }
    
    async def end_conversation(
        self,
        conversation_id: str
    ) -> Dict[str, Any]:
        """End a conversation"""
        
        conversation = await self.conversation_repo.get_by_id(conversation_id)
        
        if not conversation:
            raise ValueError("Conversation not found")
        
        conversation.status = ConversationStatus.COMPLETED
        conversation.ended_at = datetime.utcnow()
        
        await self.conversation_repo.update(conversation)
        
        return {
            "conversation_id": conversation_id,
            "status": "completed",
            "ended_at": conversation.ended_at
        }
    
    async def _generate_welcome_message(
        self,
        customer_id: Optional[str]
    ) -> str:
        """Generate personalized welcome message"""
        
        if customer_id:
            customer = await self.customer_repo.get_by_id(customer_id)
            if customer and customer.name:
                return f"""¡Hola {customer.name}! 👋

Soy tu asistente de ventas digital. Estoy aquí para ayudarte a encontrar los productos perfectos para tu hogar.

¿En qué puedo ayudarte hoy?"""
        
        return """¡Hola! 👋 Bienvenido a nuestra tienda.

Soy tu asistente de ventas digital, especializado en artículos para el hogar. Puedo ayudarte a:

✨ Buscar productos específicos
📦 Consultar disponibilidad y precios
💡 Hacer recomendaciones personalizadas
📋 Generar cotizaciones inmediatas

¿Qué estás buscando hoy?"""
