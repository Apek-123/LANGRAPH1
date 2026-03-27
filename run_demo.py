from support_agent import app
import time

def run_automated_demo():
    queries = [
        "How can I update my billing address for my monthly subscription?",
        "My router is flashing red and I have no internet. What should I do?",
        "What are your general office hours?",
        "How do I fix a teleportation glitch in my toaster?" # Should trigger retry
    ]
    
    print("\n" + "="*60)
    print("RUNNING AUTOMATED PROJECT DEMO")
    print("="*60)
    
    for q in queries:
        print(f"\n>>> USER QUERY: {q}")
        try:
            inputs = {"query": q, "retry_count": 0, "resolved": False}
            result = app.invoke(inputs)
            print(f"AGENT RESPONSE: {result['response']}")
            print("-" * 60)
            # Small delay between requests to be safe with rate limits
            time.sleep(2)
        except Exception as e:
            print(f"Error processing query: {e}")

if __name__ == "__main__":
    run_automated_demo()
