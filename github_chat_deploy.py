import streamlit as st
import anthropic
import requests

# ---------- LOGIN GATE ----------
def check_login():
    if st.session_state.get("authed"):
        return True
    st.title("🔒 Login")
    user = st.text_input("Username")
    pw = st.text_input("Password", type="password")
    if st.button("Log in"):
        users = st.secrets.get("users", {})
        if user in users and users[user] == pw:
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Wrong username or password.")
    return False

if not check_login():
    st.stop()   # nothing below runs (no API calls) until logged in

# ---------- CLIENT ----------
client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])
MODEL = "claude-sonnet-4-6"

# ---------- TOOLS ----------
def search_repos(query: str, language: str = None, sort: str = "stars") -> str:
    q = query
    if language:
        q += f" language:{language}"
    r = requests.get(
        "https://api.github.com/search/repositories",
        params={"q": q, "sort": sort, "order": "desc", "per_page": 5},
        headers={"Accept": "application/vnd.github+json"},
    )
    items = r.json().get("items", [])
    if not items:
        return "No repositories found."
    return "\n".join(
        f"{repo['full_name']} — ⭐{repo['stargazers_count']} — "
        f"{repo['description'] or 'no description'}"
        for repo in items
    )

def get_repo_details(full_name: str) -> str:
    r = requests.get(
        f"https://api.github.com/repos/{full_name}",
        headers={"Accept": "application/vnd.github+json"},
    )
    if r.status_code != 200:
        return f"Could not find repo '{full_name}'."
    d = r.json()
    return (
        f"Name: {d['full_name']}\n"
        f"Stars: {d['stargazers_count']}  Forks: {d['forks_count']}  "
        f"Open issues: {d['open_issues_count']}\n"
        f"Language: {d['language']}\n"
        f"Description: {d['description']}\n"
        f"Topics: {', '.join(d.get('topics', [])) or 'none'}\n"
        f"URL: {d['html_url']}"
    )

TOOL_FUNCTIONS = {"search_repos": search_repos, "get_repo_details": get_repo_details}

tools = [
    {
        "name": "search_repos",
        "description": "Search GitHub for repositories. Use for 'trending' or 'popular' "
                       "queries by sorting on stars.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords"},
                "language": {"type": "string", "description": "Filter by language, e.g. Python"},
                "sort": {"type": "string", "description": "stars, forks, or updated"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_repo_details",
        "description": "Get detailed info about one repository by its full name (owner/repo).",
        "input_schema": {
            "type": "object",
            "properties": {
                "full_name": {"type": "string", "description": "e.g. 'pytorch/pytorch'"},
            },
            "required": ["full_name"],
        },
    },
]

# ---------- AGENT TURN ----------
def run_turn(api_messages):
    tool_trace = []
    while True:
        resp = client.messages.create(
            model=MODEL, max_tokens=1024, tools=tools, messages=api_messages
        )
        if resp.stop_reason == "tool_use":
            api_messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    tool_trace.append(f"{block.name}({block.input})")
                    out = TOOL_FUNCTIONS[block.name](**block.input)
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": out,
                    })
            api_messages.append({"role": "user", "content": results})
            continue
        text = "".join(b.text for b in resp.content if b.type == "text")
        api_messages.append({"role": "assistant", "content": resp.content})
        return text, tool_trace

# ---------- UI ----------
st.title("🐙 GitHub Agent")
st.caption("Powered by Claude · ask about trending repos or any repo by name")

if "api_messages" not in st.session_state:
    st.session_state.api_messages = []
    st.session_state.chat = []

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg.get("tools"):
            with st.expander("🔧 tools the agent used"):
                for t in msg["tools"]:
                    st.code(t)

if prompt := st.chat_input("e.g. trending Rust repos this year"):
    st.session_state.chat.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.api_messages.append({"role": "user", "content": prompt})
    with st.chat_message("assistant"):
        with st.spinner("thinking…"):
            answer, trace = run_turn(st.session_state.api_messages)
        st.markdown(answer)
        if trace:
            with st.expander("🔧 tools the agent used"):
                for t in trace:
                    st.code(t)
    st.session_state.chat.append({"role": "assistant", "text": answer, "tools": trace})
