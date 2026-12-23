import os
from datetime import date

# Turn off CrewAI's telemetry and tracing prompts (set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

import streamlit as st
from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS


# ---------- 1. Search tool (free, no API key) ----------
@tool("DuckDuckGo Search")
def web_search(query: str) -> str:
    """Search the web. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as error:
        return f"Search failed: {error}"
    if not results:
        return "No results found. Try a different query."
    return "\n\n".join(
        f"Title: {r['title']}\nLink: {r['href']}\nSummary: {r['body'][:300]}"
        for r in results
    )


# ---------- 2. Agent, task and crew ----------
def run_research(topic: str, api_key: str) -> str:
    llm = LLM(
        # First "openai/" = use the OpenAI-style connection.
        # "openai/gpt-oss-120b" = the model's name on Groq.
        model="openai/openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.3,
        max_tokens=4000,
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Research a topic on the web and write an accurate report",
        backstory="You are a careful researcher who only reports what sources support.",
        tools=[web_search],
        llm=llm,
        max_iter=6,          # limits the number of steps (saves your free quota)
        allow_delegation=False,
        verbose=True,
    )

    task = Task(
        description=(
            "Today's date is {today}. Research this topic: {topic}\n"
            "Do 2 to 3 searches with different queries, then write the report. "
            "Use only facts and links found in the search results."
        ),
        expected_output=(
            "A Markdown report of about 500-700 words with: a title, Introduction, "
            "Key Findings, Challenges, Conclusion, and Sources (with links)."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task], verbose=True)
    result = crew.kickoff(inputs={"topic": topic, "today": str(date.today())})
    return result.raw


# ---------- 3. Streamlit page ----------
st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.write("Enter a topic. The agent searches the web and writes a report.")

topic = st.text_input("Research topic", placeholder="e.g. Solar energy in Pakistan")

if st.button("Generate report", type="primary"):
    api_key = st.secrets.get("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY is missing. Add it in your app's Settings > Secrets.")
    elif not topic.strip():
        st.warning("Please type a topic first.")
    else:
        try:
            with st.spinner("Researching... this can take a minute."):
                st.session_state.report = run_research(topic.strip(), api_key)
        except Exception as error:
            st.error(f"Something went wrong: {error}")

# Keep the report on screen even after clicking download
if "report" in st.session_state:
    st.markdown(st.session_state.report)
    st.download_button(
        "Download report", st.session_state.report,
        file_name="research_report.md", mime="text/markdown",
    )
