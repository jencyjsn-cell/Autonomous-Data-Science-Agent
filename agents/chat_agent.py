from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from state.state import AgentState
load_dotenv()

agent1_llm_api_key = os.getenv("agent1_llm")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=agent1_llm_api_key,
    temperature=0
)

def Chatting_agent(state: AgentState):
    message  = state.get("message", "")
    prompt = f"""You are a helpful, knowledgeable Data Assistant powered by Groq.
You help users understand their data, answer analytical questions, explain statistics,
and have natural conversations about datasets and data science concepts.
{message}
Guidelines:
- Answer questions clearly and concisely
- When discussing the dataset, reference actual column names and statistics
- If asked to visualize or train a model, politely note that those tasks are handled
  by specialized agents (Visualization Agent and Training Agent)
- Be conversational, friendly, and precise
- For statistical questions, provide actual numbers from the dataset when available
"""
    response = llm.invoke(prompt)
    text = response.content.strip()
    state["chatting"] = text
    return state

