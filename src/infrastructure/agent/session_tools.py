"""
Tools for managing shopping sessions in MongoDB
"""
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, List
from datetime import datetime
from ...infrastructure.database.mongodb import MongoDB


class AddProductToSessionInput(BaseModel):
    """Input for adding product to session"""
    conversation_id: str = Field(description="ID de la conversación")
    product_id: str = Field(description="ID del producto")
    product_name: str = Field(description="Nombre del producto")
    quantity: int = Field(description="Cantidad")
    price: float = Field(description="Precio unitario")


class GetSessionProductsInput(BaseModel):
    """Input for getting session products"""
    conversation_id: str = Field(description="ID de la conversación")


class AddProductToSessionTool(BaseTool):
    """Tool for adding product to session"""
    name: str = "add_product_to_session"
    description: str = """Agrega un producto a la sesión de compra activa.
    Usa esta herramienta INMEDIATAMENTE después de search_products para guardar el producto con su ID.
    Input: conversation_id, product_id, product_name, quantity, price
    Output: confirmación"""
    args_schema: Type[BaseModel] = AddProductToSessionInput
    
    async def _arun(
        self,
        conversation_id: str,
        product_id: str,
        product_name: str,
        quantity: int,
        price: float
    ) -> str:
        """Async implementation"""
        db = MongoDB.get_database()
        
        # Buscar sesión existente
        session = await db.sessions.find_one({"conversation_id": conversation_id})
        
        if session:
            # Actualizar sesión existente
            # Verificar si el producto ya existe
            product_exists = False
            for product in session.get("products", []):
                if product["product_id"] == product_id:
                    product["quantity"] = quantity
                    product["price"] = price
                    product_exists = True
                    break
            
            if not product_exists:
                # Agregar nuevo producto
                if "products" not in session:
                    session["products"] = []
                session["products"].append({
                    "product_id": product_id,
                    "product_name": product_name,
                    "quantity": quantity,
                    "price": price
                })
            
            # Actualizar sesión
            await db.sessions.update_one(
                {"conversation_id": conversation_id},
                {
                    "$set": {
                        "products": session["products"],
                        "updated_at": datetime.utcnow()
                    }
                }
            )
        else:
            # Crear nueva sesión
            await db.sessions.insert_one({
                "conversation_id": conversation_id,
                "products": [{
                    "product_id": product_id,
                    "product_name": product_name,
                    "quantity": quantity,
                    "price": price
                }],
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            })
        
        return f"✅ Producto agregado a la sesión: {quantity}x {product_name} (ID: {product_id})"
    
    def _run(self, *args, **kwargs) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")


class GetSessionProductsTool(BaseTool):
    """Tool for getting products from session"""
    name: str = "get_session_products"
    description: str = """Obtiene todos los productos de la sesión de compra activa con sus IDs.
    Usa esta herramienta cuando necesites los IDs de productos para generate_quote o confirm_order.
    Input: conversation_id
    Output: lista de productos con IDs"""
    args_schema: Type[BaseModel] = GetSessionProductsInput
    
    async def _arun(self, conversation_id: str) -> str:
        """Async implementation"""
        db = MongoDB.get_database()
        
        session = await db.sessions.find_one({"conversation_id": conversation_id})
        
        if not session or not session.get("products"):
            return "❌ No hay productos en la sesión activa."
        
        result = "📦 Productos en la sesión de compra:\n\n"
        for i, product in enumerate(session["products"], 1):
            result += f"{i}. {product['product_name']}\n"
            result += f"   Cantidad: {product['quantity']}\n"
            result += f"   Precio: ${product['price']:.2f}\n"
            result += f"   🆔 ID: {product['product_id']}\n\n"
        
        return result
    
    def _run(self, conversation_id: str) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")


class ClearSessionTool(BaseTool):
    """Tool for clearing session"""
    name: str = "clear_session"
    description: str = """Limpia la sesión de compra activa.
    Usa esto después de confirm_order o si el cliente quiere empezar de nuevo.
    Input: conversation_id
    Output: confirmación"""
    args_schema: Type[BaseModel] = GetSessionProductsInput
    
    async def _arun(self, conversation_id: str) -> str:
        """Async implementation"""
        db = MongoDB.get_database()
        
        await db.sessions.delete_one({"conversation_id": conversation_id})
        
        return "✅ Sesión de compra limpiada."
    
    def _run(self, conversation_id: str) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")
