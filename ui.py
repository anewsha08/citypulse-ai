"""
ui.py — Gradio chat interface for CityPulse AI.
Connects to the Flask backend at localhost:5000.
Run: python ui.py (after starting app.py)
"""
import gradio as gr
import requests

API_URL = "http://localhost:5000"

EXAMPLES = [
    "Which zone had the most missed pickups this month?",
    "Show me all CNG tank pressure anomalies",
    "Which truck is burning the most fuel?",
    "Give me a performance summary for the North zone",
    "Are there any routes with unusually high miss rates?",
    "How does West zone compare to the fleet average?",
]

DESCRIPTION = """
## 🚛 CityPulse AI — Smart Waste Fleet Assistant

Ask anything about your city's garbage truck fleet.  
Powered by **LangChain ReAct** + **GPT-3.5** + **CNG sensor analytics**.

> Built for SDG 11 (Sustainable Cities) — real-time fleet intelligence  
> covering 20 trucks across 5 urban zones.
"""


def ask_citypulse(message: str, history: list) -> str:
    try:
        res = requests.post(
            f"{API_URL}/query",
            json={"question": message},
            timeout=45,
        )
        if res.status_code == 200:
            return res.json().get("answer", "⚠️ Empty response from agent.")
        return f"❌ API error {res.status_code}: {res.text}"
    except requests.exceptions.ConnectionError:
        return (
            "⚠️ Cannot reach backend. Make sure `python app.py` is running on port 5000."
        )
    except Exception as exc:
        return f"❌ Unexpected error: {exc}"


with gr.Blocks(theme=gr.themes.Soft(), title="CityPulse AI") as demo:
    gr.Markdown(DESCRIPTION)
    chatbot = gr.ChatInterface(
        fn=ask_citypulse,
        examples=EXAMPLES,
        submit_btn="Ask CityPulse",
        retry_btn="🔁 Retry",
        undo_btn="↩️ Undo",
        clear_btn="🗑️ Clear",
    )

if __name__ == "__main__":
    demo.launch(share=True, server_port=7860)
