# AI Research Agent

A single CrewAI agent that searches DuckDuckGo and writes a report, using Groq (openai/gpt-oss-120b) and Streamlit.

## Deploy
1. Get a free API key at https://console.groq.com/keys
2. Upload these files to a GitHub repository.
3. On https://share.streamlit.io choose Create app, select the repo, main file `app.py`.
4. Advanced settings: Python 3.12, and in Secrets add `GROQ_API_KEY = "your_key"`
5. Click Deploy.
