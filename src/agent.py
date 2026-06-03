"""
agent.py — LangChain ReAct agent for CityPulse AI fleet intelligence.
Orchestrates FleetQueryTool and AnomalyDetectorTool with CoT reasoning.
"""
import os
import sys

# Allow running from project root or src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from langchain.agents import AgentExecutor, create_react_agent
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from tools.fleet_tool import FleetQueryTool
from tools.anomaly_tool import AnomalyDetectorTool


AGENT_PROMPT = PromptTemplate.from_template("""
You are CityPulse AI — an intelligent assistant for urban waste fleet management.
Use the available tools to answer questions accurately. Always cite data.
Think step by step. If you need to check anomalies AND fleet data, call both tools.

Available tools:
{tools}

Tool names: {tool_names}

Format your reasoning as:
  Thought: what do I need to find out?
  Action: [tool name]
  Action Input: [your query]
  Observation: [tool output]
  ... (repeat if needed)
  Thought: I now have enough information
  Final Answer: [clear, data-backed answer]

Question: {input}
{agent_scratchpad}
""")


def build_agent(model: str = "gpt-3.5-turbo", temperature: float = 0) -> AgentExecutor:
    """Build and return the CityPulse ReAct agent executor."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Add it to your .env file or environment."
        )

    llm = ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
    tools = [FleetQueryTool(), AnomalyDetectorTool()]
    agent = create_react_agent(llm, tools, AGENT_PROMPT)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=6,
        handle_parsing_errors=True,
    )


def run_demo():
    """Run a set of demo queries to showcase agent capabilities."""
    executor = build_agent()

    demo_queries = [
        "Which zone had the most missed pickups?",
        "Are there any CNG pressure anomalies I should know about?",
        "Which truck is consuming the most fuel, and by how much?",
        "Give me a performance summary across all zones.",
    ]

    print("\n" + "=" * 60)
    print("  CITYPULSE AI — AGENT DEMO")
    print("=" * 60)

    for q in demo_queries:
        print(f"\n{'─'*60}\n❓ {q}\n")
        result = executor.invoke({"input": q})
        print(f"✅ {result['output']}\n")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_demo()
