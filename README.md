# Customer Support Agent Workflow (Assignment 2)

A multi-intent customer support agent built with **LangGraph**, **RAG**, and **Groq (Llama 3.3)**. This agent dynamically routes user queries into specialized handlers and resolves them using local documentation or global technical knowledge.

## 🚀 Key Features

- **Multi-Intent Routing:** Automatically classifies queries into **Billing**, **Technical**, or **General** categories.
- **Dynamic RAG (Technical Support):** 
  - Searches a local `knowledge_base/` folder for company-specific fixes.
  - **Universal Solver:** If no local fix is found, it uses internal AI knowledge to solve **any** technical problem (Windows, Mac, Coding, etc.).
- **Specialized Billing Handler:** Provides concise summaries for invoices, refunds, and subscription updates.
- **Iterative Retry Mechanism:** If a query is unresolved, the agent automatically retries the workflow (up to 2 times).
- **Interactive Knowledge Ingestion:** Add new documentation live using the `/add` command.

---

## 📂 Project Structure

- `support_agent.py`: Core implementation (LangGraph, Routing, RAG, and Nodes).
- `run_demo.py`: Automated demo script running all 3 query types + retry loop.
- `knowledge_base/`: Folder containing technical documentation (.txt files).
- `.env`: Environment variables (API Keys).
- `requirements.txt`: Python dependencies.

---

## 🛠 Setup Instructions

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API Key:**
   Ensure your `.env` file contains a valid Groq API key:
   ```env
   GROQ_API_KEY=your_api_key_here
   ```

3. **Run the Automated Demo:**
   ```bash
   python run_demo.py
   ```

4. **Start Interactive Chat:**
   ```bash
   python support_agent.py
   ```

---

## 🔄 Flow of Execution

1. **Input:** User sends a query (e.g., "My router is red").
2. **Classification:** The `classifier_node` analyzes the intent and returns a label.
3. **Routing:** LangGraph directs the state to the corresponding handler based on the label.
4. **Processing:**
   - **Billing/General:** Handled directly by the LLM.
   - **Technical:**
     - Step A: Search `knowledge_base/` for local fixes (RAG).
     - Step B: If not found, use LLM's internal technical knowledge (Dynamic Solver).
5. **Evaluation:** The `evaluator_node` checks if the response is "unresolved."
6. **Retry Loop:** If unresolved, it loops back to step 2 (increments `retry_count`).
7. **Output:** Final response is delivered to the user.

---

## 💡 Example Queries to Try

- **Technical (Local):** `My router is flashing red, help!`
- **Technical (Global):** `How do I fix a blue screen error on Windows 11?`
- **Billing:** `How can I get a refund for my last month?`
- **General:** `What are your office hours?`
- **Dynamic Ingestion:** `/add Printer Fix | Unplug and plug it back in.`
