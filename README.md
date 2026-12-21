# NexaAI

Streamlit chatbot using Groq (openai/gpt-oss-120b), Google Serper and LangGraph memory.

## Run on Windows (VS Code)

1. Install Python 3.11 or newer.
2. Open the `NexaAI` folder in VS Code, then open a terminal (Ctrl + `).
3. Create a virtual environment: `python -m venv .venv`
4. Activate it: `.venv\Scripts\activate`
   (In PowerShell, if blocked, first run `Set-ExecutionPolicy -Scope Process RemoteSigned`.)
5. Install packages: `pip install -r requirements.txt`
6. Create a file named `.env` in the folder:

       GROQ_API_KEY=your_groq_key
       SERPER_API_KEY=your_serper_key

   Get the keys from console.groq.com and serper.dev.
7. Start the app: `streamlit run app.py`
8. Open http://localhost:8501

Chat history and memory last only while the app and browser session are running.
Never upload `.env` to GitHub.
