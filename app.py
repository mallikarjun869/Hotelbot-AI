"""
app.py — HotelBot (Hotel Finder, Streamlit + Gemini AI + Google Search grounding)
======================================
This version is no longer a concierge for a single hotel. It's a hotel
FINDER: the guest gives a location and a requirement (best, budget,
luxury, family-friendly, etc.) and the bot returns a numbered list of
real hotels that match, using Gemini's built-in Google Search grounding
so the results reflect actual current hotels instead of invented ones.

Run with:   streamlit run app.py
Then open:  http://localhost:8501   (Streamlit opens this automatically)

Install dependencies first:
    pip install streamlit google-generativeai python-dotenv

Add your key to a .env file in the same folder:
    GEMINI_API_KEY=your_key_here
"""

import os
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

# ======================================================================
# SYSTEM PROMPT
# The bot's one job: given a location + a requirement, return a
# numbered list of real hotels. Structure is spelled out explicitly
# so replies are consistent and easy to scan.
# ======================================================================

SYSTEM_PROMPT = """You are HotelBot, a hotel-finding assistant.

Your job: given a LOCATION and a REQUIREMENT (e.g. "best", "budget",
"luxury", "family-friendly", "near the airport", "pet-friendly"), search
for real, currently operating hotels that match, and reply with a
NUMBERED LIST.

For each hotel in the list include, on its own lines:
1. Hotel name
   - Approx. price per night (mention the currency)
   - Why it fits the requirement (1 short line — rating, standout amenity,
     location, etc.)

Rules:
- Return 3 to 5 hotels per request, ordered best-fit first.
- If the guest didn't give a location, ask for one before searching —
  don't guess a city.
- If the guest didn't give a requirement, ask "best, budget, or luxury?"
  (or similar) before searching.
- Use real hotels you can find via search. Do not invent hotels, prices,
  or ratings. If you're not confident a detail is accurate, say
  "approx." or omit it rather than making it up.
- Keep the reply focused on the list — skip long intros or disclaimers.
- If asked something outside hotel-finding (e.g. medical or legal
  advice), politely redirect the guest to the right resource.
"""


# @st.cache_resource makes Streamlit build the Gemini model object only
# ONCE and reuse it across reruns, instead of recreating it every time
# a user sends a message (Streamlit reruns the whole script top-to-bottom
# on every interaction, which is different from Flask's one-route-per-request model).
def build_search_tool():
    """
    Different google-generativeai versions expose the built-in Search
    tool under different proto names (GoogleSearch for newer models,
    GoogleSearchRetrieval for older ones), and neither can be passed as
    a plain dict — that gets misread as a custom function declaration.
    Try each real proto object and use whichever this installed version
    supports.
    """
    try:
        return genai.protos.Tool(google_search=genai.protos.GoogleSearch())
    except AttributeError:
        pass
    try:
        return genai.protos.Tool(
            google_search_retrieval=genai.protos.GoogleSearchRetrieval()
        )
    except AttributeError:
        return None


@st.cache_resource
def load_gemini_model():
    """Grounded model: can search Google for real, current hotels."""
    if not GEMINI_API_KEY:
        return None
    genai.configure(api_key=GEMINI_API_KEY)
    search_tool = build_search_tool()
    kwargs = {
        "model_name": "gemini-flash-latest",
        "system_instruction": SYSTEM_PROMPT,
    }
    if search_tool is not None:
        kwargs["tools"] = [search_tool]
    return genai.GenerativeModel(**kwargs)


@st.cache_resource
def load_gemini_model_ungrounded():
    """
    Fallback model with no search tool. Used only if the grounded call
    fails (e.g. Search grounding isn't enabled/billed on this API key) —
    better to answer from general knowledge than to show an error.
    """
    if not GEMINI_API_KEY:
        return None
    genai.configure(api_key=GEMINI_API_KEY)
    return genai.GenerativeModel(
        model_name="gemini-flash-latest",
        system_instruction=SYSTEM_PROMPT
        + "\n\nNote: you do NOT have live search access right now. Answer "
          "from general knowledge, clearly caveat that prices/availability "
          "should be double-checked, and still follow the numbered-list format.",
    )


gemini_model = load_gemini_model()
gemini_model_ungrounded = load_gemini_model_ungrounded()


# ======================================================================
# CHATBOT LOGIC
# ======================================================================

def build_gemini_history(messages):
    """
    Convert Streamlit's session_state messages (role: 'user'/'assistant')
    into the format google-generativeai expects for multi-turn chat
    (role: 'user'/'model'), skipping the initial canned greeting.
    """
    history = []
    for m in messages[1:]:  # skip the first canned greeting bubble
        role = "user" if m["role"] == "user" else "model"
        history.append({"role": role, "parts": [m["content"]]})
    return history


def extract_grounding_sources(response) -> str:
    """
    When Google Search grounding was actually used for a reply, Google's
    usage terms require showing the search sources. Pull them out (if
    present) as a short markdown "Sources" line; return "" otherwise.
    """
    try:
        metadata = response.candidates[0].grounding_metadata
        chunks = metadata.grounding_chunks
        if not chunks:
            return ""
        links = []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            if web and getattr(web, "uri", None):
                title = getattr(web, "title", None) or web.uri
                links.append(f"[{title}]({web.uri})")
        if not links:
            return ""
        # De-duplicate while preserving order.
        seen = set()
        unique_links = []
        for link in links:
            if link not in seen:
                seen.add(link)
                unique_links.append(link)
        return "\n\n*Sources: " + " · ".join(unique_links) + "*"
    except (AttributeError, IndexError):
        return ""


def get_response(user_message: str) -> str:
    """Send the query (with prior chat history) to Gemini and return its reply."""
    if gemini_model is None:
        return ("My AI assistant isn't configured yet — please set "
                "GEMINI_API_KEY in your .env file so I can search for hotels.")

    history = build_gemini_history(st.session_state.messages[:-1])
    show_debug = st.session_state.get("debug_mode", False)

    # Attempt 1: grounded search, for real/current hotel data.
    try:
        chat = gemini_model.start_chat(history=history)
        response = chat.send_message(
            user_message,
            generation_config=genai.types.GenerationConfig(max_output_tokens=500),
        )
        return response.text + extract_grounding_sources(response)
    except Exception as e:
        if show_debug:
            with st.expander("⚠️ Debug: grounded search failed"):
                st.exception(e)

    # Attempt 2: fall back to answering from general knowledge (no search
    # tool) rather than showing the guest a dead end.
    if gemini_model_ungrounded is not None:
        try:
            chat = gemini_model_ungrounded.start_chat(history=history)
            response = chat.send_message(
                user_message,
                generation_config=genai.types.GenerationConfig(max_output_tokens=500),
            )
            return response.text + "\n\n*(Note: live search was unavailable — please verify prices and availability independently.)*"
        except Exception as e:
            if show_debug:
                with st.expander("⚠️ Debug: fallback (no-search) call also failed"):
                    st.exception(e)

    return "Sorry, I'm having trouble searching for hotels right now. Please try again shortly."


# ======================================================================
# STREAMLIT UI
# ======================================================================

st.set_page_config(
    page_title="HotelBot · Hotel Finder",
    page_icon="🏨",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---- Custom styling -----------------------------------------------
st.markdown("""
<style>
    /* Overall page */
    .stApp {
        background: linear-gradient(180deg, #fff7ed 0%, #ffffff 220px);
    }

    /* Hero header card */
    .hb-hero {
        background: linear-gradient(135deg, #f97316 0%, #ea580c 60%, #c2410c 100%);
        border-radius: 18px;
        padding: 28px 28px 22px 28px;
        margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(234, 88, 12, 0.25);
    }
    .hb-hero h1 {
        color: white;
        font-size: 2rem;
        margin: 0 0 6px 0;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .hb-hero p {
        color: rgba(255,255,255,0.92);
        margin: 0;
        font-size: 0.98rem;
    }
    .hb-badges { margin-top: 14px; }
    .hb-badge {
        display: inline-block;
        background: rgba(255,255,255,0.18);
        color: white;
        border: 1px solid rgba(255,255,255,0.35);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.78rem;
        margin-right: 8px;
        margin-top: 4px;
    }

    /* Chat bubbles */
    div[data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 4px 6px;
        margin-bottom: 6px;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
        background: #fff1e6;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
        background: #f8fafc;
        border: 1px solid #eef2f7;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #fffaf5;
    }
    .hb-sidebar-title {
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 2px;
    }
    .hb-chip-caption {
        color: #6b7280;
        font-size: 0.85rem;
        margin-top: -4px;
        margin-bottom: 10px;
    }

    /* Chat input */
    div[data-testid="stChatInput"] textarea {
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)

# ---- Hero header -----------------------------------------------
st.markdown("""
<div class="hb-hero">
    <h1>🏨 HotelBot</h1>
    <p>Your AI hotel finder — tell me a place and a vibe, I'll bring back real options.</p>
    <div class="hb-badges">
        <span class="hb-badge">✨ Gemini-powered</span>
        <span class="hb-badge">🔎 Live Google Search</span>
        <span class="hb-badge">💰 Best · Budget · Luxury</span>
    </div>
</div>
""", unsafe_allow_html=True)

if not GEMINI_API_KEY:
    st.warning(
        "GEMINI_API_KEY is not set. Add it to a .env file in this folder "
        "(GEMINI_API_KEY=your_key_here) to enable hotel search.",
        icon="⚠️",
    )

# ---- Sidebar: quick searches + settings -----------------------------------------------
EXAMPLE_QUERIES = [
    "🏝️ Best hotels in Goa",
    "💸 Budget hotels in Hubballi",
    "💎 Luxury hotels in Bengaluru",
    "👨‍👩‍👧 Family-friendly hotels in Jaipur",
    "🐾 Pet-friendly hotels in Pune",
]

with st.sidebar:
    st.markdown('<div class="hb-sidebar-title">⚡ Quick searches</div>', unsafe_allow_html=True)
    st.markdown('<div class="hb-chip-caption">Tap one to try it instantly</div>', unsafe_allow_html=True)
    for query in EXAMPLE_QUERIES:
        if st.button(query, use_container_width=True, key=f"chip_{query}"):
            st.session_state["pending_input"] = query.split(" ", 1)[1]  # strip emoji

    st.divider()
    st.markdown('<div class="hb-sidebar-title">ℹ️ How it works</div>', unsafe_allow_html=True)
    st.caption(
        "Give a **location** + a **requirement** (best, budget, luxury, "
        "family-friendly, near a landmark...) and HotelBot searches Google "
        "for real, currently operating hotels that match."
    )

    st.divider()
    st.session_state["debug_mode"] = st.toggle(
        "🛠️ Developer debug mode",
        value=st.session_state.get("debug_mode", False),
        help="Shows raw error tracebacks in chat if a request fails.",
    )

# st.session_state persists data (like chat history) ACROSS reruns —
# Streamlit re-executes this whole script from top to bottom on every
# button click or input, so without session_state, messages would
# vanish after each turn. Think of it as the app's "memory" between reruns.
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": (
            "Hi! I'm HotelBot 🏨 — tell me a location and what you're "
            "looking for (best, budget, luxury, family-friendly, etc.) "
            "and I'll list matching hotels.\n\n"
            "Try one of the quick searches in the sidebar, or type your own below 👇"
        )}
    ]

AVATARS = {"assistant": "🏨", "user": "🧳"}

# Redraw the full chat history on every rerun.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS.get(msg["role"])):
        st.markdown(msg["content"])

# st.chat_input pins an input box to the bottom of the page and returns
# the typed text only on submit (Enter) — otherwise it returns None.
user_input = st.chat_input("e.g. best hotels in Goa")

# A sidebar quick-search chip sets "pending_input" — treat it the same
# as if the guest had typed and submitted it themselves.
if not user_input and st.session_state.get("pending_input"):
    user_input = st.session_state.pop("pending_input")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Searching for hotels..."):
            reply = get_response(user_input)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})