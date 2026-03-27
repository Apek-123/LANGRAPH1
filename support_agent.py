import os
import time
import sys
import logging
from typing import TypedDict, Annotated, List, Union
from dotenv import load_dotenv

# Silence noisy ecosystem logs
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# Configuration
API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = "llama-3.3-70b-versatile"
KNOWLEDGE_BASE_DIR = "knowledge_base"

# Initialize LLM
llm = ChatGroq(
    model=MODEL_NAME, 
    groq_api_key=API_KEY,
    temperature=0.1,
    max_tokens=512
)

# 1. Optimized RAG Setup
def setup_rag():
    print(f"--- INITIALIZING KNOWLEDGE BASE ---")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    if not os.path.exists(KNOWLEDGE_BASE_DIR):
        os.makedirs(KNOWLEDGE_BASE_DIR)
        
    files = [f for f in os.listdir(KNOWLEDGE_BASE_DIR) if f.endswith(".txt")]
    
    docs = []
    if not files:
        docs = ["No technical data available."]
    else:
        for file in files:
            with open(os.path.join(KNOWLEDGE_BASE_DIR, file), "r") as f:
                docs.append(f.read())
    
    vectorstore = FAISS.from_texts(docs, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 2})

retriever = setup_rag()

# 2. State Definition
class AgentState(TypedDict):
    query: str
    category: str
    response: str
    retry_count: int
    resolved: bool

# 3. Robust Rate-Limit Aware Execution
def safe_invoke(chain, inputs):
    """Wrapper to handle Rate Limit errors with progressive wait times."""
    max_attempts = 5
    for attempt in range(max_attempts):
        try:
            return chain.invoke(inputs)
        except Exception as e:
            err_str = str(e).lower()
            if ("429" in err_str or "rate limit" in err_str) and attempt < max_attempts - 1:
                wait_time = 5 * (attempt + 1)
                print(f"\n[QUOTA] Rate limit hit. Waiting {wait_time}s to resolve...")
                time.sleep(wait_time)
            else:
                raise e

def get_text_content(message):
    return str(message.content)

# 4. Nodes

def classifier_node(state: AgentState):
    print("\n[LOG] Analyzing Query Intent (Universal Solver)...")
    prompt = ChatPromptTemplate.from_template(
        "Analyze this request: '{query}'\n"
        "Classify into one of these paths:\n"
        "1. 'Billing': Payments, invoices, subscriptions, or refunds.\n"
        "2. 'Technical': ANY technical problem, troubleshooting, how-to, coding, errors, or tech help.\n"
        "3. 'General': Company hours, locations, or general chat.\n"
        "Return ONLY the word: 'Billing', 'Technical', or 'General'."
    )
    chain = prompt | llm
    res = safe_invoke(chain, {"query": state["query"]})
    category = get_text_content(res).strip()
    return {"category": category}

def billing_handler(state: AgentState):
    print("[LOG] Routing to Billing Specialist...")
    prompt = ChatPromptTemplate.from_template(
        "Provide a concise summary for this billing query: {query}"
    )
    chain = prompt | llm
    res = safe_invoke(chain, {"query": state["query"]})
    return {"response": get_text_content(res)}

def technical_handler(state: AgentState):
    print("[LOG] Initiating Universal Technical Solver...")
    query = state["query"]
    
    # Check local knowledge base first (for company specific info)
    docs = retriever.invoke(query)
    context = "\n".join([doc.page_content for doc in docs])
    
    # Universal Prompt for Dynamic Troubleshooting
    prompt = ChatPromptTemplate.from_template(
        "You are an expert technical support engineer. Your goal is to resolve the user's issue COMPLETELY.\n\n"
        "USER QUERY: {query}\n\n"
        "COMPANY CONTEXT (IF RELEVANT):\n{context}\n\n"
        "INSTRUCTION:\n"
        "1. If context matches, prioritize it.\n"
        "2. If context is missing/irrelevant, use your own full technical intelligence to solve the user's problem.\n"
        "3. Provide a step-by-step resolution. Be professional and technical.\n"
        "4. NEVER say you can't help. Provide a fix or troubleshooting plan for any technical query."
    )
    
    chain = prompt | llm
    res = safe_invoke(chain, {"query": query, "context": context})
    return {"response": get_text_content(res)}

def general_handler(state: AgentState):
    print("[LOG] Routing to General Support...")
    prompt = ChatPromptTemplate.from_template(
        "Answer this general query concisely: {query}"
    )
    chain = prompt | llm
    res = safe_invoke(chain, {"query": state["query"]})
    return {"response": get_text_content(res)}

def evaluator_node(state: AgentState):
    print("[LOG] Evaluating Resolution Status...")
    response = state["response"]
    unresolved_markers = ["unable to resolve", "don't know", "can't help", "not found"]
    is_unresolved = any(marker in response.lower() for marker in unresolved_markers)
    
    if is_unresolved and state["retry_count"] < 2:
        print(f"[RETRY] Unresolved. Iterating workflow (Attempt {state['retry_count'] + 1})...")
        return {"resolved": False, "retry_count": state["retry_count"] + 1}
    else:
        return {"resolved": True}

# 5. Build Graph
workflow = StateGraph(AgentState)
workflow.add_node("classifier", classifier_node)
workflow.add_node("billing", billing_handler)
workflow.add_node("technical", technical_handler)
workflow.add_node("general", general_handler)
workflow.add_node("evaluator", evaluator_node)

workflow.set_entry_point("classifier")

def route_logic(state):
    cat = state["category"].lower()
    if "billing" in cat: return "billing"
    if "technical" in cat: return "technical"
    return "general"

workflow.add_conditional_edges("classifier", route_logic, {
    "billing": "billing", 
    "technical": "technical", 
    "general": "general"
})

workflow.add_edge("billing", "evaluator")
workflow.add_edge("technical", "evaluator")
workflow.add_edge("general", "evaluator")

workflow.add_conditional_edges("evaluator", lambda x: END if x["resolved"] else "retry", {
    END: END, 
    "retry": "classifier"
})

app = workflow.compile()

# 6. Interactive Main
def run():
    global retriever
    print("\n" + "="*50)
    print("DYNAMIC CUSTOMER SUPPORT AGENT (GROQ): ONLINE")
    print("COMMANDS:")
    print("  /add [Title] | [Content]  -> Add new technical knowledge (Keep on ONE line)")
    print("  exit                      -> Quit the agent")
    print("="*50)
    
    while True:
        try:
            user_input = input("\nUSER > ").strip()
            if user_input.lower() in ["exit", "quit"]: break
            if not user_input: continue
            
            # Dynamic Knowledge Ingestion
            if user_input.startswith("/add "):
                try:
                    # Parse command: /add Title | Content
                    parts = user_input[5:].split("|")
                    if len(parts) < 2:
                        print("Error: Use format '/add Title | Content'")
                        continue
                        
                    title = parts[0].strip().replace(" ", "_")
                    content = parts[1].strip()
                    
                    # Create the new dynamic document
                    file_path = os.path.join(KNOWLEDGE_BASE_DIR, f"{title}.txt")
                    with open(file_path, "w") as f:
                        f.write(content)
                    
                    # Re-initialize retriever to include new data
                    print(f"--- INGESTING NEW KNOWLEDGE: {title} ---")
                    retriever = setup_rag()
                    print(f"--- SUCCESS: Knowledge base updated with '{title}' ---")
                    continue
                except Exception as ex:
                    print(f"Error adding knowledge: {ex}")
                    continue
                
            result = app.invoke({"query": user_input, "retry_count": 0, "resolved": False})
            print(f"\nAGENT > {result['response']}")
            
        except KeyboardInterrupt: break
        except Exception as e: print(f"\n[ERROR] {e}")

if __name__ == "__main__":
    run()
