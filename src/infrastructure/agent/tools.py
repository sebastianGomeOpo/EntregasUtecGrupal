"""
LangChain tools for the sales agent
"""
from langchain.tools import BaseTool
from typing import Optional, Type, List
from pydantic import BaseModel, Field
from ...domain.entities import Product, Quote, QuoteItem
from ...domain.repositories import IProductRepository, IVectorStoreRepository
from datetime import datetime, timedelta
import uuid


# Tool Input Schemas

class SearchProductsInput(BaseModel):
    """Input schema for search_products tool"""
    query: str = Field(description="Consulta de búsqueda del producto")
    limit: int = Field(default=5, description="Número máximo de resultados")


class CheckStockInput(BaseModel):
    """Input schema for check_stock tool"""
    product_id: str = Field(description="ID del producto")


class GetPriceInput(BaseModel):
    """Input schema for get_price tool"""
    product_id: str = Field(description="ID del producto")


class GenerateQuoteInput(BaseModel):
    """Input schema for generate_quote tool"""
    conversation_id: str = Field(description="ID de la conversación")
    product_ids: List[str] = Field(description="Lista de IDs de productos")
    quantities: List[int] = Field(description="Lista de cantidades correspondientes")


class ConfirmOrderInput(BaseModel):
    """Input schema for confirm_order tool"""
    quote_id: str = Field(description="ID de la cotización a confirmar")
    product_ids: List[str] = Field(description="Lista de IDs de productos")
    quantities: List[int] = Field(description="Lista de cantidades correspondientes")
    customer_name: str = Field(description="Nombre completo del cliente")
    customer_address: str = Field(description="Dirección completa de entrega")
    district: str = Field(description="Distrito de entrega en Lima")
    customer_phone: str = Field(default="", description="Teléfono del cliente (opcional)")
    customer_email: str = Field(default="", description="Email del cliente (opcional)")


class CalculateShippingInput(BaseModel):
    """Input schema for calculate_shipping tool"""
    district: str = Field(description="Distrito de entrega en Lima, Perú")


# Tool Implementations

class SearchProductsTool(BaseTool):
    """Tool for searching products using RAG"""
    name: str = "search_products"
    description: str = """Busca productos en el catálogo usando búsqueda semántica.
    Usa esta herramienta cuando el cliente pregunte por productos o necesite recomendaciones.
    Input: consulta de búsqueda en lenguaje natural
    Output: lista de productos relevantes con sus detalles"""
    args_schema: Type[BaseModel] = SearchProductsInput
    vectorstore: IVectorStoreRepository = None
    
    model_config = {"arbitrary_types_allowed": True}
    
    def __init__(self, vectorstore: IVectorStoreRepository):
        super().__init__(vectorstore=vectorstore)
    
    async def _arun(self, query: str, limit: int = 5) -> str:
        """Async implementation"""
        products = await self.vectorstore.search_products(query, top_k=limit)
        
        if not products:
            return "No se encontraron productos que coincidan con la búsqueda."
        
        result = "Productos encontrados:\n\n"
        for i, product in enumerate(products, 1):
            stock = product.get('stock', 0)
            product_id = product.get('id')
            
            # Solo mostrar stock si es 0
            if stock == 0:
                result += f"{i}. **{product.get('name', 'Sin nombre')}** ❌ SIN STOCK\n"
            else:
                result += f"{i}. **{product.get('name', 'Sin nombre')}**\n"
            
            result += f"   📝 {product.get('description', 'Sin descripción')}\n"
            result += f"   💰 **Precio:** ${product.get('price', 0):.2f}\n"
            
            if stock == 0:
                result += f"   ⚠️ Producto sin disponibilidad\n"
            
            result += f"   🆔 **USA ESTE ID:** `{product_id}`\n\n"
        
        return result
    
    def _run(self, query: str, limit: int = 5) -> str:
        """Sync implementation (not used but required)"""
        raise NotImplementedError("Use async version")


class CheckStockTool(BaseTool):
    """Tool for checking product stock"""
    name: str = "check_stock"
    description: str = """Verifica la disponibilidad de stock de un producto específico.
    Usa esta herramienta para validar disponibilidad ANTES de generar cotizaciones.
    Input: ID del producto
    Output: disponibilidad (NO mostrar cantidad exacta al cliente)"""
    args_schema: Type[BaseModel] = CheckStockInput
    product_repo: IProductRepository = None
    vectorstore: IVectorStoreRepository = None
    
    model_config = {"arbitrary_types_allowed": True}
    
    def __init__(self, product_repo: IProductRepository, vectorstore: IVectorStoreRepository):
        super().__init__(product_repo=product_repo, vectorstore=vectorstore)
    
    async def _arun(self, product_id: str) -> str:
        """Async implementation"""
        stock = await self.product_repo.check_stock(product_id)
        product = await self.product_repo.get_by_id(product_id)
        
        if not product:
            return "❌ Producto no encontrado"
        
        if stock > 0:
            # Hay stock - solo confirmar disponibilidad SIN cantidad
            return f"✅ **{product.name}** está disponible para compra"
        else:
            # Sin stock - recomendar alternativas
            result = f"❌ **{product.name}** no tiene stock disponible.\n\n"
            
            # Buscar productos similares
            similar = await self.vectorstore.search_products(product.name, top_k=5)
            
            alternatives = []
            for sim_product in similar:
                # Filtrar: no mostrar el mismo producto y solo con stock
                if sim_product.get('id') != product_id and sim_product.get('stock', 0) > 0:
                    alternatives.append(sim_product)
                    if len(alternatives) == 3:
                        break
            
            if alternatives:
                result += "💡 **Te recomiendo estos productos similares:**\n\n"
                for i, alt in enumerate(alternatives, 1):
                    result += f"{i}. **{alt.get('name')}**\n"
                    result += f"   💰 ${alt.get('price', 0):.2f}\n"
                    result += f"   📝 {alt.get('description', '')[:80]}...\n"
                    result += f"   🔍 _ID: {alt.get('id')}_\n\n"
            else:
                result += "Lo siento, no tenemos alternativas similares disponibles en este momento."
            
            return result
    
    def _run(self, product_id: str) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")


class GetPriceTool(BaseTool):
    """Tool for getting product price"""
    name: str = "get_price"
    description: str = """Obtiene el precio actualizado de un producto específico.
    Usa esta herramienta para consultar precios en tiempo real.
    Input: ID del producto
    Output: precio actual del producto"""
    args_schema: Type[BaseModel] = GetPriceInput
    product_repo: IProductRepository = None
    
    model_config = {"arbitrary_types_allowed": True}
    
    def __init__(self, product_repo: IProductRepository):
        super().__init__(product_repo=product_repo)
    
    async def _arun(self, product_id: str) -> str:
        """Async implementation"""
        product = await self.product_repo.get_by_id(product_id)
        
        if product:
            return f"Precio de {product.name}: ${product.price:.2f}"
        else:
            return "❌ Producto no encontrado"
    
    def _run(self, product_id: str) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")


class RecommendProductsTool(BaseTool):
    """Tool for recommending related products"""
    name: str = "recommend_products"
    description: str = """Recomienda productos relacionados basándose en la categoría o características.
    Usa esta herramienta para hacer cross-selling o upselling.
    Input: ID del producto o categoría
    Output: lista de productos recomendados"""
    vectorstore: IVectorStoreRepository = None
    product_repo: IProductRepository = None
    
    model_config = {"arbitrary_types_allowed": True}
    
    def __init__(self, vectorstore: IVectorStoreRepository, product_repo: IProductRepository):
        super().__init__(vectorstore=vectorstore, product_repo=product_repo)
    
    async def _arun(self, product_id: str) -> str:
        """Async implementation"""
        product = await self.product_repo.get_by_id(product_id)
        
        if not product:
            return "❌ Producto no encontrado"
        
        # Search for similar products
        query = f"{product.category} {product.name}"
        similar = await self.vectorstore.search_products(query, top_k=4)
        
        # Filter out the original product
        recommendations = [p for p in similar if p.get('id') != product_id][:3]
        
        if not recommendations:
            return "No hay recomendaciones disponibles en este momento."
        
        result = f"Productos relacionados con {product.name}:\n\n"
        for i, rec in enumerate(recommendations, 1):
            result += f"{i}. {rec.get('name')}\n"
            result += f"   Precio: ${rec.get('price', 0):.2f}\n"
            result += f"   Stock: {rec.get('stock', 0)} unidades\n\n"
        
        return result
    
    def _run(self, product_id: str) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")


class GenerateQuoteTool(BaseTool):
    """Tool for generating a quote"""
    name: str = "generate_quote"
    description: str = """Genera una cotización formal para el cliente.
    Usa esta herramienta SOLO cuando el cliente confirme qué productos quiere comprar.
    IMPORTANTE: Valida el stock ANTES de generar la cotización.
    Input: ID de conversación, lista de IDs de productos y cantidades
    Output: cotización detallada con precios y totales"""
    args_schema: Type[BaseModel] = GenerateQuoteInput
    product_repo: IProductRepository = None
    
    model_config = {"arbitrary_types_allowed": True}
    
    def __init__(self, product_repo: IProductRepository):
        super().__init__(product_repo=product_repo)
    
    async def _arun(self, conversation_id: str, product_ids: List[str], quantities: List[int]) -> str:
        """Async implementation"""
        if len(product_ids) != len(quantities):
            return "❌ Error: El número de productos y cantidades no coincide"
        
        items = []
        subtotal = 0.0
        
        for product_id, quantity in zip(product_ids, quantities):
            # Double check stock (guardrail requirement)
            stock = await self.product_repo.check_stock(product_id)
            product = await self.product_repo.get_by_id(product_id)
            
            if not product:
                return f"❌ Error: Producto {product_id} no encontrado"
            
            if stock < quantity:
                return f"❌ Stock insuficiente para {product.name}. Disponible: {stock}, Solicitado: {quantity}"
            
            item_total = product.price * quantity
            items.append({
                "product_name": product.name,
                "quantity": quantity,
                "unit_price": product.price,
                "subtotal": item_total
            })
            subtotal += item_total
        
        # Calculate tax and total
        tax = subtotal * 0.16  # 16% tax
        total = subtotal + tax
        
        # Format quote
        quote_id = str(uuid.uuid4())
        quote_text = f"""
╔══════════════════════════════════════╗
║         COTIZACIÓN #{quote_id[:8]}         ║
╚══════════════════════════════════════╝

Fecha: {datetime.now().strftime('%d/%m/%Y %H:%M')}
Válida hasta: {(datetime.now() + timedelta(days=7)).strftime('%d/%m/%Y')}

PRODUCTOS:
"""
        
        for i, item in enumerate(items, 1):
            quote_text += f"\n{i}. {item['product_name']}"
            quote_text += f"\n   Cantidad: {item['quantity']}"
            quote_text += f"\n   Precio unitario: ${item['unit_price']:.2f}"
            quote_text += f"\n   Subtotal: ${item['subtotal']:.2f}\n"
        
        quote_text += f"""
─────────────────────────────────────
Subtotal:        ${subtotal:.2f}
IVA (16%):       ${tax:.2f}
─────────────────────────────────────
TOTAL:           ${total:.2f}
═════════════════════════════════════

¿Deseas confirmar esta cotización y proceder con la compra?
"""
        
        return quote_text
    
    def _run(self, conversation_id: str, product_ids: List[str], quantities: List[int]) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")


class CalculateShippingTool(BaseTool):
    """Tool for calculating shipping cost based on district"""
    name: str = "calculate_shipping"
    description: str = """Calcula el costo de envío según el distrito de Lima.
    Usa esta herramienta ANTES de generar la cotización final para incluir el costo de envío.
    Input: distrito de entrega
    Output: costo de envío en USD"""
    args_schema: Type[BaseModel] = CalculateShippingInput
    
    model_config = {"arbitrary_types_allowed": True}
    
    async def _arun(self, district: str) -> str:
        """Async implementation"""
        from ...infrastructure.database.mongodb import MongoDB
        
        db = MongoDB.get_database()
        
        # Search for district (case-insensitive)
        district_data = await db.districts.find_one(
            {"name": {"$regex": f"^{district}$", "$options": "i"}}
        )
        
        if district_data:
            return f"""
✅ Costo de envío calculado:

**Distrito:** {district_data['name']}
**Zona:** {district_data['zone']}
**Tarifa de envío:** ${district_data['rate']:.2f}

Este costo se agregará al total de tu pedido.
"""
        else:
            # Find similar district names
            similar = await db.districts.find(
                {"name": {"$regex": district, "$options": "i"}}
            ).limit(5).to_list(length=5)
            
            if similar:
                suggestions = "\n".join([f"- {d['name']}" for d in similar])
                return f"""
❌ Distrito "{district}" no encontrado.

¿Te refieres a alguno de estos?
{suggestions}
"""
            else:
                return f"""
❌ Distrito "{district}" no encontrado en nuestra base de datos.
Por favor verifica el nombre del distrito o contacta a servicio al cliente.
"""
    
    def _run(self, district: str) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")


class ConfirmOrderTool(BaseTool):
    """Tool for confirming order and updating stock"""
    name: str = "confirm_order"
    description: str = """Confirma el pedido del cliente, descuenta stock y guarda en la base de datos.
    Usa esta herramienta SOLO cuando el cliente confirme explícitamente que desea proceder con la compra.
    IMPORTANTE: Solo usar después de generar y mostrar la cotización al cliente.
    Input: quote_id (ID de la cotización), product_ids (lista), quantities (lista)
    Output: confirmación del pedido con número de orden"""
    args_schema: Type[BaseModel] = ConfirmOrderInput
    product_repo: IProductRepository = None
    
    model_config = {"arbitrary_types_allowed": True}
    
    def __init__(self, product_repo: IProductRepository):
        super().__init__(product_repo=product_repo)
    
    async def _arun(
        self, 
        quote_id: str, 
        product_ids: List[str], 
        quantities: List[int],
        customer_name: str,
        customer_address: str,
        district: str,
        customer_phone: str = "",
        customer_email: str = ""
    ) -> str:
        """Async implementation"""
        if len(product_ids) != len(quantities):
            return "❌ Error: El número de productos y cantidades no coincide"
        
        order_id = str(uuid.uuid4())[:8]
        
        # Get shipping cost
        from ...infrastructure.database.mongodb import MongoDB
        db = MongoDB.get_database()
        
        district_data = await db.districts.find_one(
            {"name": {"$regex": f"^{district}$", "$options": "i"}}
        )
        
        if not district_data:
            return f"❌ Error: Distrito '{district}' no encontrado. Por favor verifica el nombre."
        
        shipping_cost = district_data['rate']
        
        # Collect order items and calculate totals
        items = []
        subtotal = 0.0
        
        # Descontar stock y validar
        for product_id, quantity in zip(product_ids, quantities):
            product = await self.product_repo.get_by_id(product_id)
            
            if not product:
                return f"❌ Error: Producto no encontrado"
            
            # Verificar stock disponible
            if product.stock < quantity:
                return f"❌ Stock insuficiente para {product.name}. Disponible: {product.stock}"
            
            # Calcular subtotal del item
            item_subtotal = product.price * quantity
            subtotal += item_subtotal
            
            items.append({
                'name': product.name,
                'quantity': quantity,
                'price': product.price,
                'subtotal': item_subtotal
            })
            
            # Descontar stock
            await self.product_repo.update_stock(product_id, -quantity)
        
        # Calculate tax and total
        tax_rate = 16
        tax = subtotal * (tax_rate / 100)
        total = subtotal + tax + shipping_cost
        
        # Generate PDF
        from ..services.pdf_generator import PDFGenerator
        from datetime import datetime, timedelta
        
        order_data = {
            'order_id': order_id,
            'quote_id': quote_id[:8],
            'date': datetime.now().strftime('%d/%m/%Y'),
            'valid_until': (datetime.now() + timedelta(days=7)).strftime('%d/%m/%Y'),
            'customer_name': customer_name,
            'customer_address': customer_address,
            'customer_phone': customer_phone,
            'customer_email': customer_email,
            'district': district_data['name'],
            'items': items,
            'subtotal': subtotal,
            'tax_rate': tax_rate,
            'tax': tax,
            'shipping_cost': shipping_cost,
            'total': total
        }
        
        # Save order to database
        await db.orders.insert_one({
            **order_data,
            'created_at': datetime.now().isoformat(),
            'status': 'pending_payment'
        })
        
        pdf_path = PDFGenerator.generate_purchase_order(order_data)
        pdf_filename = f"orden_{order_id}.pdf"
        
        return f"""
✅ ¡PEDIDO CONFIRMADO!

**Número de orden:** {order_id.upper()}
**Cliente:** {customer_name}
**Dirección de entrega:** {customer_address}, {district_data['name']}

**Resumen Financiero:**
- Subtotal: ${subtotal:.2f}
- Envío ({district_data['name']}): ${shipping_cost:.2f}
- IVA (16%): ${tax:.2f}
- **TOTAL: ${total:.2f}**

Tu pedido ha sido procesado exitosamente y el stock ha sido reservado.

📄 **Descargar Orden de Compra:**
[Haz clic aquí para descargar tu orden en PDF](/api/download/pdf/{pdf_filename})

**Próximos pasos:**
1. Descarga y guarda tu orden de compra
2. Realiza el pago según las instrucciones en el PDF
3. Envíanos el comprobante de pago a ventas@tiendahogar.com
4. Tu pedido será enviado una vez confirmado el pago

¡Gracias por tu compra! 🎉
"""
    
    def _run(self, quote_id: str, product_ids: List[str], quantities: List[int]) -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")


class EscalateToHumanTool(BaseTool):
    """Tool for escalating to a human agent"""
    name: str = "escalate_to_human"
    description: str = """Escala la conversación a un agente humano.
    Usa esta herramienta cuando:
    - El cliente expresa frustración o enojo
    - La consulta está fuera de tu conocimiento
    - El cliente solicita explícitamente hablar con un humano
    - La situación requiere autorización especial
    Input: razón de la escalación
    Output: confirmación de escalación"""
    
    async def _arun(self, reason: str = "Solicitud del cliente") -> str:
        """Async implementation"""
        return f"""
🔔 CONVERSACIÓN ESCALADA A AGENTE HUMANO

Razón: {reason}

Un miembro de nuestro equipo de ventas se pondrá en contacto contigo en breve.
Tiempo estimado de respuesta: 5-10 minutos

Gracias por tu paciencia.
"""
    
    def _run(self, reason: str = "Solicitud del cliente") -> str:
        """Sync implementation"""
        raise NotImplementedError("Use async version")
