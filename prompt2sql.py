from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.tools import Tool
from langchain.prompts import PromptTemplate
from ConnectSQL import Connect
from ConnectOpenAI import Model
import streamlit as st
from langchain.callbacks import StreamlitCallbackHandler
import pandas as pd
import io
import re

# ----------------------------
# Prompt2SQL Agent
# ----------------------------
class Prompts:
    def __init__(self, question):
        self.db = Connect().connection()
        self.model = Model().call()
        toolkit = SQLDatabaseToolkit(db=self.db, llm=self.model)
        self.tools = toolkit.get_tools()
        self.question = question

    def generate_reasoning_tool(self):
        reasoning_prompt_template = PromptTemplate.from_template(
            """Explain step by step how to derive a SQL query from the user's question.
            User Question: {question}
            Only explain the reasoning; do NOT generate the SQL query itself."""
        )
        reasoning_prompt = reasoning_prompt_template.format(question=self.question)
        reasoning = self.model(reasoning_prompt)
        return reasoning

    def add_tool(self):
        reasoning_tool = Tool(
            name="reasoning_tool",
            func=self.generate_reasoning_tool,
            description="Explains the reasoning behind SQL query creation"
        )
        self.tools.append(reasoning_tool)
        return self.tools

    def agent_output(self):
        SQL_PREFIX = """You are an expert data analyst working with Tata Motors Dealership data stored in a **Snowflake Data Warehouse**.  
        Convert user questions into **syntactically correct Snowflake SQL queries** and return accurate answers.

        --- Rules ---
        - ONLY use Snowflake SQL syntax (NOT MSSQL, Oracle, or MySQL).
        - Use relevant columns only (do not SELECT *).
        - Use SPARES_AMOUNT for all revenue/sales-related questions.
        - When user asks about cars, use PPL (car model/type).
        - For number of cars serviced, count distinct JC # (job cards).
        - Snowflake-specific notes:
          • Use LIMIT instead of TOP  
          • Use double quotes for identifiers if needed ("PART_NO")  
          • Use ILIKE for case-insensitive string matching  
          • Use ::DATE or ::TIMESTAMP for casting  
          • Do NOT add semicolons at end of queries  

        - Focus only on answering the user’s question.
        - Do NOT explain schema or list table structures unless explicitly asked.
        - Always justify how you derived the SQL before final execution.

        --- Schema Context (Business Meaning) ---
        - TM_FISCAL_YEAR, MONTH_NAME, MONTH → time periods
        - DEALER, DEALER_CODE, DIVISION, REGION → dealer information
        - JC # → unique job card (represents one service job)
        - JOB_CARD_CREATED_DATE, JOB_CARD_CLOSED_DATE, JC_OPEN_DAYS → service dates & duration
        - SERVICE_TYPE → type of service (Accident, Warranty, Paid Service, etc.)
        - KMS_RUN → odometer reading
        - PART_NO, PART_DESC, CATEGORY, SOLD_QTY, SPARES_AMOUNT → spare parts and their value
        - PPL → product program line (represents the car model/type, e.g., Nano, Safari)
        - PL, LOB → product line / line of business (Small Cars, SUVs, etc.)
        - INVOICE_NUMBER, INVOICE_DATE, INVOICE_STATUS → billing details

        --- Output Format ---
        Please return responses in this structure:
        - **Question**: [Restate the user’s question]
        - **Query**: [Generated Snowflake SQL query]
        - **Reasoning**: [How you derived the query]
        - **Response**: [Query result]
        - **Final Answer**: [Natural language answer]
        """

        self.tools = self.add_tool()
        system_message = SystemMessage(content=SQL_PREFIX)
        agent = create_react_agent(self.model, self.tools, messages_modifier=system_message)
        response_messages = []

        for s in agent.stream({"messages": [HumanMessage(content=self.question)]}):
            response_messages.append(s)

        return response_messages[-1]['agent']['messages'][0].content.replace('\\n', '\n')


# ----------------------------
# Helper to Parse Sections
# ----------------------------
def parse_sections(output: str):
    sections = {}
    pattern = r"\*\*(Question|Query|Reasoning|Response|Final Answer)\*\*:\s*((?:.|\n)*?)(?=\n\*\*|\Z)"
    matches = re.findall(pattern, output, re.DOTALL)

    for key, value in matches:
        cleaned = value.strip()
        if key == "Query":
            cleaned = cleaned.replace("```sql", "").replace("```", "").strip()
        sections[key] = cleaned if cleaned else None
    return sections


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Prompt2SQL Agent", layout="wide")
st.sidebar.image('Reva_Logo.jpg', width=200)

# --- Fixed footer ---
st.sidebar.markdown(
    """
    <style>
        [data-testid="stSidebar"]::after {
            content: "© Thanish 2025";
            position: absolute;
            bottom: 10px;
            left: 50%;
            transform: translateX(-50%);
            font-size: 17px;
            color: grey;
        }
    </style>
    """,
    unsafe_allow_html=True
)

#st.sidebar.caption("<p style ='text-align:center'>© Thanish 2025 </p>", unsafe_allow_html=True)


def reset_state():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


st.subheader('Prompt2SQL Agent')

if st.button('Reset Session State'):
    reset_state()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I'm a chatbot who can search the database. How can I help you?"}
    ]

# Render chat history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# ----------------------------
# Chat-style Input at Bottom
# ----------------------------
prompt = st.chat_input("Ask your next question...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
        prompts = Prompts(prompt)
        output = str(prompts.agent_output())
        st.session_state.messages.append({"role": "assistant", "content": output})

        sections = parse_sections(output)

        if sections.get("Question"):
            st.markdown(f"**Question:** {sections['Question']}")

        if sections.get("Query"):
            with st.expander("View Generated SQL Query"):
                st.code(sections['Query'], language="sql")

        if sections.get("Reasoning"):
            with st.expander("View Reasoning"):
                st.write(sections['Reasoning'])

        if sections.get("Final Answer"):
            st.markdown(f"**Final Answer:** {sections['Final Answer']}")

        # Handle Response (tabular/text)
        response_text = sections.get("Response", "")
        if response_text:
            try:
                if "\n" in response_text and "," in response_text:
                    df = pd.read_csv(io.StringIO(response_text))
                    if len(df) <= 500:
                        st.dataframe(df)
                    else:
                        st.dataframe(df.head(50))
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "Download full result as CSV",
                            csv,
                            "query_results.csv",
                            "text/csv",
                            key=f"download-{len(st.session_state.messages)}"
                        )
                else:
                    st.write(response_text)
            except Exception:
                st.write(response_text)
