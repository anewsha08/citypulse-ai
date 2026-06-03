"""
prompt_engine.py — Chain-of-Thought + few-shot prompt templates for CityPulse AI.
Implements IBM-style prompt engineering: CoT reasoning, role priming, and structured output.
"""
from langchain.prompts import PromptTemplate

# ── Chain-of-thought fleet query template ───────────────────────────────────
QUERY_TEMPLATE = PromptTemplate(
    input_variables=["question", "context"],
    template="""You are CityPulse AI, a fleet intelligence assistant for urban waste management.
Think step by step before answering. Always cite the specific data you used.

Fleet data context:
{context}

--- Few-shot examples ---

Q: How many missed pickups in North zone last week?
A: Let me check the fleet logs filtered to North zone and missed_pickup=1.
   Step 1 → Filter zone == "North"
   Step 2 → Sum missed_pickup column
   Result: 3 missed pickups from 22 trips → 13.6% miss rate (fleet avg: 12%). 
   North zone is slightly above average — monitor next 7 days.

Q: Which truck has the highest fuel usage?
A: Scanning fuel_kg column grouped by truck_id, sorting descending.
   Step 1 → groupby("truck_id")["fuel_kg"].mean()
   Step 2 → sort descending, take top result
   Result: TRK-007 averaged 24.3 kg/trip — 35% above fleet average of 18 kg.
   Recommended action: Schedule engine inspection for TRK-007.

Q: Are there any dangerous CNG pressure readings?
A: Checking tank_pressure_bar column against thresholds (safe: 185–260 bar).
   Step 1 → Filter rows where pressure < 185 or > 260
   Step 2 → Classify severity and flag truck IDs
   Result: 2 trucks flagged — TRK-012 at 155 bar (CRITICAL) and TRK-004 at 271 bar (MEDIUM).

--- Now answer this question ---

Q: {question}
A: Let me think through this step by step.""",
)

# ── Anomaly explanation template ─────────────────────────────────────────────
ANOMALY_TEMPLATE = PromptTemplate(
    input_variables=["anomalies", "question"],
    template="""You are a CNG fuel system safety analyst with expertise in compressed natural gas vehicles.

Detected anomalies from fleet sensors:
{anomalies}

Based on these anomalies, answer the following question clearly and concisely.
Structure your response as:
  1. Likely Cause — what is probably happening
  2. Risk Level — LOW / MEDIUM / HIGH / CRITICAL (with one-line justification)
  3. Recommended Action — specific, actionable steps for the fleet manager

Question: {question}
Answer:""",
)

# ── Weekly zone summary template ─────────────────────────────────────────────
SUMMARY_TEMPLATE = PromptTemplate(
    input_variables=["zone", "stats"],
    template="""Generate a concise fleet performance summary for the {zone} zone fleet manager.

Zone statistics:
{stats}

Rules:
- 2–3 sentences maximum
- Lead with the single most important metric (positive or negative)
- End with exactly one concrete action item
- Use plain English — no jargon

Summary:""",
)

# ── Maintenance recommendation template ──────────────────────────────────────
MAINTENANCE_TEMPLATE = PromptTemplate(
    input_variables=["truck_id", "readings"],
    template="""You are a predictive maintenance AI for CNG-powered garbage trucks.

Truck {truck_id} sensor readings:
{readings}

Generate a maintenance priority assessment:
  - Priority: IMMEDIATE / SCHEDULED / MONITOR
  - Component at risk: [tank / engine / route optimizer / fuel system]
  - Estimated downtime if ignored: [timeframe]
  - Recommended service interval: [days]

Assessment:""",
)
