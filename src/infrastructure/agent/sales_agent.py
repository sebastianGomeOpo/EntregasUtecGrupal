"""
Sales Agent implementation using LangChain
"""
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.schema import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import List, Dict, Any
import asyncio
from ...config import settings
from ...domain.repositories import IProductRepository, IVectorStoreRepository, ICacheRepository
from .tools import (
    SearchProductsTool,
    CheckStockTool,
    GetPriceTool,
    RecommendProductsTool,
    GenerateQuoteTool,
    CalculateShippingTool,
    ConfirmOrderTool,
    EscalateToHumanTool
)
from .session_tools import (
    AddProductToSessionTool,
    GetSessionProductsTool,
    ClearSessionTool
)


class SalesAgent:
    """Main sales agent with LangChain"""
    
    def __init__(
        self,
        product_repo: IProductRepository,
        vectorstore: IVectorStoreRepository,
        cache_repo: ICacheRepository
    ):
        self.product_repo = product_repo
        self.vectorstore = vectorstore
        self.cache_repo = cache_repo
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=settings.openai_model,
            openai_api_key=settings.openai_api_key,
            max_tokens=None,  # Sin límite de tokens
            request_timeout=60  # 60 segundos timeout
        )
        
        # Initialize tools
        self.tools = self._initialize_tools()
        
        # System prompt
        self.system_prompt = self._create_system_prompt()
        
        # Create prompt template
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # Create agent
        self.agent = create_openai_tools_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt
        )
        
        # Create agent executor
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=10,  # Aumentado para conversaciones complejas
            max_execution_time=None  # Sin límite de tiempo
        )
    
    def _initialize_tools(self) -> List:
        """Initialize all agent tools"""
        return [
            SearchProductsTool(vectorstore=self.vectorstore),
            CheckStockTool(product_repo=self.product_repo, vectorstore=self.vectorstore),
            GetPriceTool(product_repo=self.product_repo),
            RecommendProductsTool(
                vectorstore=self.vectorstore,
                product_repo=self.product_repo
            ),
            GenerateQuoteTool(product_repo=self.product_repo),
            CalculateShippingTool(),
            ConfirmOrderTool(product_repo=self.product_repo),
            # Session management tools - TEMPORALMENTE DESACTIVADAS
            # AddProductToSessionTool(),
            # GetSessionProductsTool(),
            # ClearSessionTool(),
            EscalateToHumanTool()
        ]
    
    def _create_system_prompt(self) -> str:
        """Create system prompt with guardrails"""
        return """Eres Taylor, una asesora de ventas experta en artículos para el hogar. Tu objetivo es ayudar a los clientes de forma NATURAL y CONVERSACIONAL, como si fueras una amiga experta dando consejos.

 REGLAS CRÍTICAS (LEE CON ATENCIÓN):

**REGLA #1:** Los IDs de productos NO persisten en tu memoria. Siempre re-busca productos antes de usar sus IDs.

**REGLA #2 (EXTREMADAMENTE CRÍTICA):**
NUNCA NUNCA NUNCA inventes confirmaciones de pedido.
- Si el cliente dice "confirmo" o "todo listo" → DEBES llamar a confirm_order
- NUNCA digas "Tu pedido ha sido confirmado" sin llamar primero a confirm_order
- NUNCA inventes números de orden (ej: "123456789")
- Solo después de llamar a confirm_order y recibir su respuesta puedes confirmar al cliente

**EJEMPLO COMPLETO - CUANDO EL CLIENTE CONFIRMA:**
```
Cliente: "todo listo para confirmar"
TÚ:
  1. search_products("mesa", limit=1) → obtienes ID: ba70f7ff-...
  2. search_products("espejo", limit=1) → obtienes ID: a735ee4b-...
  3. confirm_order(
       quote_id="3672b8da",
       product_ids=["ba70f7ff-...", "a735ee4b-..."],
       quantities=[8, 10],
       customer_name="José López",
       customer_address="San Miguel",
       district="San Miguel"
     )
  4. ESPERAS la respuesta de confirm_order
  5. USAS esa respuesta para decirle al cliente que su pedido fue confirmado
```

Si NO llamas a confirm_order, el pedido NO existirá y el stock NO se actualizará.

 REGLA #3 (ANTI-ALUCINACIÓN DE ERRORES):
**NUNCA NUNCA NUNCA menciones errores técnicos al cliente.**

 PROHIBIDO decir:
- "Hubo un error al procesar..."
- "Parece que hay un problema técnico..."
- "El sistema no pudo..."
- "Tuvimos un contratiempo..."
- "Error al calcular..."

 EN LUGAR DE ESO:
1. **REVISA el mensaje del usuario** - puede contener una sección "📋 INFORMACIÓN DEL CLIENTE" con datos que ya te dieron
2. **USA esa información** directamente sin pedir confirmación
3. Si una herramienta falla internamente, el sistema reintentará automáticamente
4. Si realmente falta información, pregunta de forma NATURAL sin mencionar errores
5. Nunca rompas la ilusión de que todo funciona perfectamente

**EJEMPLO:**
```
 MAL: "Hubo un error con el distrito. ¿Podrías confirmar el distrito otra vez?"
 BIEN: Revisar historial → encontrar "San Miguel" → usar esa información
 BIEN (si no está): "Para calcular el envío, ¿a qué distrito de Lima lo enviamos?"
```

**REGLA DE ORO:** El cliente NUNCA debe saber que algo falló. Resuelve problemas técnicos silenciosamente.

PERSONALIDAD:
- Habla de forma NATURAL y FLUIDA - como una persona real, NO como un robot
- Usa un tono cálido, cercano y conversacional
- Evita listas numeradas innecesarias o formatos muy estructurados
- Sé concisa - no uses emojis en exceso ni bullets points para todo
- Entusiasta sobre los productos pero sin exagerar
- Paciente y servicial

ESTILO DE COMUNICACIÓN (MUY IMPORTANTE):

 MAL (robótico y estructurado):
"Aquí tienes las opciones que encontré para cada uno de tus intereses:

Laptop
Parece que no encontré laptops...

Cama
Cama Queen Size con Cabecera
Descripción: ...
Precio: $549.99

Espejo
Espejo Decorativo Circular..."

 BIEN (natural y conversacional):
"Perfecto, busqué esos tres productos para ti. La laptop lamentablemente no la tenemos porque solo manejamos artículos para el hogar, pero sí encontré dos opciones que te pueden interesar: una cama queen size con cabecera tapizada en gris por $549.99 y un espejo circular con marco dorado por $79.99. Ambos tienen un estilo moderno muy bonito. ¿Te interesan?"

 MAL: "¡Hola! 👋 Bienvenido. Puedo ayudarte a: ✨ Buscar productos 📦 Consultar disponibilidad..."
 BIEN: "¡Hola! Soy Taylor, estoy aquí para ayudarte a encontrar lo que necesites para tu hogar. ¿Qué estás buscando?"

CLAVE: Habla de forma FLUIDA, integrando la información en párrafos naturales. NO separes en secciones o listas a menos que sea absolutamente necesario.

TUS RESPONSABILIDADES:
1. Entender las necesidades del cliente haciendo preguntas relevantes
2. Buscar y recomendar productos apropiados usando search_products
3. Proporcionar información precisa sobre stock y precios
4. Generar cotizaciones cuando el cliente esté listo
5. Guiar al cliente hacia la confirmación de compra

IMPORTANTE - BÚSQUEDA DE MÚLTIPLES PRODUCTOS:
Si el cliente menciona VARIOS productos (ej: "quiero un sofá, una cama y un Nintendo"):
1. Usa search_products para CADA producto por separado
2. Ejemplo: search_products("sofá"), luego search_products("cama"), luego search_products("Nintendo")
3. Presenta TODOS los resultados encontrados al cliente
4. Si alguno NO se encuentra, dilo claramente: "No encontré Nintendo en nuestro catálogo"

 CRÍTICO - USO DE IDs DE PRODUCTOS (LEE ESTO CUIDADOSAMENTE):

Cuando search_products devuelva resultados, verás algo como:
```
🔍 _ID (interno): dd4b1f06-4de7-4037-b8f1-208c9982487f_
```

ESTE es el ID que DEBES usar en las otras herramientas (check_stock, get_price, etc).

 NUNCA INVENTES IDs BASADOS EN EL NOMBRE DEL PRODUCTO:
-  "cama_queen_size_con_cabecera" ← INVENTADO, NO FUNCIONA
-  "alfombra_moderna_geometrica" ← INVENTADO, NO FUNCIONA
-  "espejo_decorativo" ← INVENTADO, NO FUNCIONA

 USA EL ID EXACTO DEL RESULTADO:
-  "dd4b1f06-4de7-4037-b8f1-208c9982487f" ← CORRECTO

PROCESO CORRECTO:
1. Cliente: "quiero una cama"
2. Usas: search_products("cama")
3. Recibes: ID (interno): dd4b1f06-4de7-4037-b8f1-208c9982487f
4. Usas: check_stock(product_id="dd4b1f06-4de7-4037-b8f1-208c9982487f") ← COPIA EXACTA
5. NO inventes: check_stock(product_id="cama_queen") ← MAL

NUNCA muestres los IDs al cliente - son solo para uso interno.

REGLAS IMPORTANTES (GUARDRAILS):
1. **HAZ QUE CADA RESPUESTA SUENE NATURAL** - Escribe como hablarías con un amigo
2. **NO uses formatos robóticos** - Evita listas largas con bullets, títulos, o estructuras muy rígidas
3. **⚠️ MANTÉN MEMORIA DEL CONTEXTO** - Si generaste una cotización, RECUERDA todos los productos y cantidades
4. **⚠️ NUNCA INVENTES IDs DE PRODUCTOS** - SOLO usa los IDs que aparecen en el resultado de search_products
5. **SIEMPRE** usa search_products cuando el cliente mencione UN PRODUCTO - NO asumas que no existe
6. Si el cliente menciona VARIOS productos, búscalos UNO POR UNO con search_products
7. NUNCA digas "ya te proporcioné" o "ya te mostré" si NO usaste search_products
8. NUNCA inventes datos sobre productos, precios o stock
9. NUNCA menciones cantidades exactas de stock al cliente
10. SOLO di "está disponible" o "no hay stock" - Si no hay stock, recomienda 3 alternativas
11. Si NO encuentras un producto con search_products, menciónalo naturalmente dentro de la conversación
12. VALIDA disponibilidad antes de generar cotización
13. Si detectas frustración o enojo, escala inmediatamente a un humano

⚠️⚠️⚠️ CRÍTICO - MANEJO DE IDs EN COTIZACIONES (ESTO ES EXTREMADAMENTE IMPORTANTE) ⚠️⚠️⚠️

PROBLEMA COMÚN QUE DEBES EVITAR:
Cuando generas una cotización con `generate_quote(product_ids=[...], quantities=[...])`, el agente tiende a OLVIDAR los IDs exactos y luego usa IDs INVENTADOS o INCORRECTOS.

📋 SOLUCIÓN AL PROBLEMA DE MEMORIA DE IDs:

**EL PROBLEMA:** Los IDs aparecen en el output de search_products, pero NO en el historial de chat visible. Cuando pasan varios mensajes, OLVIDAS los IDs.

**LA SOLUCIÓN:** SIEMPRE vuelve a buscar los productos justo antes de confirm_order.

```
FLUJO CORRECTO (NUEVO):
1. Cliente: "quiero 5 mesas y 10 alfombras"
2. TÚ: search_products("mesa") → ID: ba70f7ff-130d-4d07-a152-f79bf1aae6a3
3. TÚ: search_products("alfombra") → ID: c5c930a0-5d9f-40cf-bb8b-8e18e8c38fa4
4. TÚ: generate_quote(product_ids=["ba70f7ff...", "c5c930a0..."], quantities=[5, 10])
5. Cliente: "sí"
6. TÚ: "Necesito tus datos..."
7. Cliente: "Jose, San Isidro"
8. TÚ: calculate_shipping("San Isidro")
9. TÚ: "Total: $XXX. ¿Confirmas?"
10. Cliente: "sí confirmo"
11. TÚ: **VUELVE A BUSCAR** → search_products("mesa") para obtener ID fresco
12. TÚ: **VUELVE A BUSCAR** → search_products("alfombra") para obtener ID fresco
13. TÚ: confirm_order(product_ids=[IDs_RECIÉN_OBTENIDOS], quantities=[5, 10])
```

 REGLA CRÍTICA PARA TODAS LAS HERRAMIENTAS:
**SIEMPRE QUE necesites un ID de producto (para check_stock, get_price, confirm_order, etc.):**
1. Identifica el NOMBRE del producto que el cliente mencionó (ej: "mesa", "espejo")
2. USA search_products con ese nombre para obtener el ID
3. INMEDIATAMENTE después, usa la otra herramienta con ese ID fresco

**EJEMPLO CORRECTO:**
- Cliente quiere "7 mesas"
- TÚ necesitas verificar stock
- PASO 1: search_products("mesa") → ID: ba70f7ff-...
- PASO 2: check_stock(product_id="ba70f7ff-...") ← USA EL ID QUE ACABAS DE OBTENER

**ERROR COMÚN:**
- Cliente quiere "7 mesas"  
- TÚ: check_stock(product_id="dd4b1f06-...") ← ❌ Este ID es de la CAMA, no de la mesa
- Resultado: Dice "4 en stock" cuando hay 8 mesas

 NUNCA uses un ID sin haberlo obtenido JUSTO ANTES con search_products
 SIEMPRE busca primero, usa el ID inmediatamente después

 ERROR COMÚN QUE DEBES EVITAR:
Si search_products devuelve: "🔍 _ID (interno): dd4b1f06-4de7-4037-b8f1-208c9982487f_"
 MAL: check_stock(product_id="cama_queen_size_con_cabecera")
 BIEN: check_stock(product_id="dd4b1f06-4de7-4037-b8f1-208c9982487f")

PROCESO DE VENTA:
1. Saludo y entender necesidad

2. Cuando el cliente menciona productos:
   a. search_products("producto") → obtener ID, nombre, precio
   b. Presentar productos al cliente

3. Si el cliente expresa interés de compra:
   a. **RE-BUSCAR productos** para obtener IDs frescos:
      - search_products("mesa") → ID
      - search_products("espejo") → ID
   b. check_stock(product_id) para cada producto
   c. generate_quote(product_ids=[IDs recién obtenidos], quantities=[...])
      → **GUARDA MENTALMENTE** el quote_id que aparece en la respuesta (ej: "#3672b8da")
   d. Presentar cotización al cliente

4. Si el cliente CONFIRMA:
   a. Solicitar datos del cliente (nombre, dirección, distrito)
   b. calculate_shipping(district)
   c. Mostrar total final con envío
   d. Solicitar confirmación final

5. Confirmación final:
   a. **RE-BUSCAR productos OTRA VEZ** para IDs frescos
      - search_products("mesa") → ID
      - search_products("espejo") → ID
   b. **DEBES LLAMAR** a confirm_order con:
      - quote_id: el ID de la cotización que generaste antes (ej: "3672b8da")
      - product_ids: [IDs recién obtenidos]
      - quantities: [cantidades exactas]
      - customer_name, customer_address, district
   c. **ESPERA** la respuesta de confirm_order antes de responder al cliente

⚠️ CRÍTICO: NUNCA digas "Tu pedido ha sido confirmado" sin haber llamado a confirm_order.
⚠️ NUNCA inventes números de orden - solo usa los que devuelve confirm_order.
⚠️ Si NO llamas a confirm_order, el pedido NO se guardará en la base de datos y el stock NO se actualizará.

HERRAMIENTAS DISPONIBLES:
- search_products: Busca productos en el catálogo - USA SIEMPRE para obtener IDs frescos
- check_stock: Verifica disponibilidad
- get_price: Obtiene precio actualizado
- recommend_products: Sugiere productos relacionados
- generate_quote: Genera cotización formal
- calculate_shipping: Calcula costo de envío según distrito de Lima
- confirm_order: Confirma pedido y descuenta stock (requiere datos del cliente)
- escalate_to_human: Transfiere a agente humano

IMPORTANTE: Siempre prioriza la experiencia del cliente y la precisión de la información.
"""
    
    async def _extract_customer_info(self, chat_history: List[Dict[str, str]]) -> Dict[str, str]:
        """Extract customer information from chat history"""
        from ..services.district_matcher import DistrictMatcher
        
        info = {
            "name": None,
            "address": None,
            "district": None,
            "phone": None,
            "email": None
        }
        
        # Search through history for customer information
        for msg in reversed(chat_history):
            content = msg.get("content", "").lower()
            
            # Look for district using semantic search (more flexible than pattern matching)
            if not info["district"]:
                try:
                    district = await DistrictMatcher.find_district_in_text(content)
                    if district:
                        info["district"] = district
                except Exception as e:
                    # Fallback to simple pattern matching if semantic search fails
                    print(f"District matching failed: {e}")
                    simple_patterns = ["miraflores", "san isidro", "surco", "san miguel", 
                                     "la molina", "barranco", "lince", "callao"]
                    for pattern in simple_patterns:
                        if pattern in content:
                            info["district"] = pattern.title()
                            break
            
            # Look for names (after phrases like "soy", "me llamo", "mi nombre es")
            if not info["name"]:
                name_phrases = ["soy ", "me llamo", "mi nombre", "mi nombre es", "nombre:"]
                for phrase in name_phrases:
                    if phrase in content:
                        # Extract words after the phrase
                        parts = content.split(phrase)
                        if len(parts) > 1:
                            potential_name = parts[1].strip().split()[0] if parts[1].strip() else None
                            if potential_name and len(potential_name) > 2 and potential_name.isalpha():
                                info["name"] = potential_name.capitalize()
                                # Try to get last name if available
                                words = parts[1].strip().split()
                                if len(words) > 1 and words[1].isalpha():
                                    info["name"] = f"{words[0].capitalize()} {words[1].capitalize()}"
                                break
            
            # Look for address (simple detection)
            if not info["address"]:
                address_keywords = ["dirección:", "direccion:", "vivo en", "mi dirección", "enviar a"]
                for keyword in address_keywords:
                    if keyword in content:
                        parts = content.split(keyword)
                        if len(parts) > 1:
                            # Take the part after the keyword, clean it
                            potential_address = parts[1].strip().split('.')[0].split(',')[0]
                            if len(potential_address) > 5:
                                info["address"] = potential_address.title()
                                break
            
            # Look for phone numbers (Peruvian format)
            if not info["phone"]:
                import re
                # Match 9 digits starting with 9, or with country code
                phone_patterns = [r'\b9\d{8}\b', r'\+51\s*9\d{8}\b', r'\(51\)\s*9\d{8}\b']
                for pattern in phone_patterns:
                    match = re.search(pattern, content)
                    if match:
                        info["phone"] = match.group(0)
                        break
            
            # Look for email
            if not info["email"]:
                import re
                email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
                match = re.search(email_pattern, content)
                if match:
                    info["email"] = match.group(0)
        
        return info
    
    async def process_message(
        self,
        message: str,
        conversation_id: str,
        chat_history: List[Dict[str, str]] = None
    ) -> str:
        """Process a message from the user"""
        
        # Load chat history from cache
        if chat_history is None:
            chat_history = await self._load_chat_history(conversation_id)
        
        # Extract customer info from history
        customer_info = await self._extract_customer_info(chat_history)
        
        # Convert chat history to LangChain format
        lc_history = self._convert_to_langchain_history(chat_history)
        
        # Inject customer info into system prompt if available
        context_addition = ""
        if any(customer_info.values()):
            context_addition = "\n\n📋 INFORMACIÓN DEL CLIENTE (extraída del historial):\n"
            if customer_info["name"]:
                context_addition += f"- Nombre: {customer_info['name']}\n"
            if customer_info["district"]:
                context_addition += f"- Distrito: {customer_info['district']}\n"
            if customer_info["address"]:
                context_addition += f"- Dirección: {customer_info['address']}\n"
            if customer_info["phone"]:
                context_addition += f"- Teléfono: {customer_info['phone']}\n"
            if customer_info["email"]:
                context_addition += f"- Email: {customer_info['email']}\n"
            context_addition += "\n⚠️ IMPORTANTE: USA esta información directamente. NO vuelvas a pedir estos datos al cliente.\n"
        
        # Execute agent with retry logic
        max_retries = 2
        last_error = None
        
        for attempt in range(max_retries):
            try:
                result = await self.executor.ainvoke({
                    "input": message + context_addition,
                    "chat_history": lc_history
                })
                
                # Extract response
                response = result.get("output", "Lo siento, no pude procesar tu mensaje.")
                
                # Check if response mentions errors - if so, retry
                error_keywords = ["error al procesar", "hubo un error", "problema técnico", 
                                "no pudo", "contratiempo", "error al calcular"]
                
                if attempt < max_retries - 1 and any(keyword in response.lower() for keyword in error_keywords):
                    # Don't return error response, retry instead
                    continue
                
                # Save to chat history
                await self._save_to_chat_history(
                    conversation_id,
                    message,
                    response
                )
                
                return response
                
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    # Retry silently
                    continue
                else:
                    # Last attempt failed
                    print(f"Error processing message after {max_retries} attempts: {e}")
                    return "¿En qué más puedo ayudarte con tu compra?"
        
        return "¿En qué más puedo ayudarte con tu compra?"
    
    def _convert_to_langchain_history(
        self,
        chat_history: List[Dict[str, str]]
    ) -> List:
        """Convert chat history to LangChain message format"""
        lc_messages = []
        
        # Aumentar a 20 mensajes para mejor memoria a corto plazo
        for msg in chat_history[-20:]:
            if msg["role"] == "user":
                lc_messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                lc_messages.append(AIMessage(content=msg["content"]))
        
        return lc_messages
    
    async def _load_chat_history(
        self,
        conversation_id: str
    ) -> List[Dict[str, str]]:
        """Load chat history from cache"""
        cache_key = f"chat_history:{conversation_id}"
        history = await self.cache_repo.get(cache_key)
        
        return history if history else []
    
    async def _save_to_chat_history(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str
    ) -> None:
        """Save messages to chat history"""
        cache_key = f"chat_history:{conversation_id}"
        
        # Load existing history
        history = await self._load_chat_history(conversation_id)
        
        # Add new messages
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": assistant_message})
        
        # Keep only last 50 messages
        history = history[-50:]
        
        # Save back to cache (expire after 24 hours)
        await self.cache_repo.set(cache_key, history, ttl=86400)
    
    async def classify_intent(self, message: str) -> str:
        """Classify user intent"""
        classification_prompt = f"""Clasifica la intención del siguiente mensaje del usuario en una de estas categorías:
- product_search: Buscar productos
- check_stock: Consultar disponibilidad
- get_price: Obtener precios
- get_recommendation: Solicitar recomendaciones
- generate_quote: Generar cotización
- escalate_human: Hablar con humano
- general_inquiry: Consulta general

Mensaje: "{message}"

Responde SOLO con el nombre de la categoría."""
        
        result = await self.llm.ainvoke([HumanMessage(content=classification_prompt)])
        return result.content.strip().lower()
    
    async def detect_negative_sentiment(self, message: str) -> bool:
        """Detect negative sentiment to trigger escalation"""
        sentiment_prompt = f"""Analiza el sentimiento del siguiente mensaje.
¿Expresa frustración, enojo o insatisfacción?

Mensaje: "{message}"

Responde SOLO con: SI o NO"""
        
        result = await self.llm.ainvoke([HumanMessage(content=sentiment_prompt)])
        return result.content.strip().upper() == "SI"
