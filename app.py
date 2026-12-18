
import streamlit as st
from pathlib import Path
import hmac
import csv
import uuid
import re
from datetime import datetime

from rag_engine import RAGEngine

from Database import (
    initialize_database,
    create_session,
    save_message,
    get_messages,
    get_sessions,
    save_feedback,
    delete_old_chats
)


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Axis Bank AI Assistant",
    page_icon="🏦",
    layout="wide"
)


# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_FOLDER = BASE_DIR / "data" / "documents"
SUPPORT_TICKET_FILE = BASE_DIR / "support_tickets.csv"

OUT_OF_CONTEXT_MESSAGE = (
    "Sorry, I couldn't find a relevant answer in the banking knowledge base. "
    "I can help with debit card and ATM-related questions. "
    "If you need further assistance, you can contact our human customer support team below."
)

BANKING_KB_UNAVAILABLE_MESSAGE = (
    "The banking knowledge base is currently unavailable. "
    "Please contact customer support or try again later."
)


# ---------------- SESSION STATE DEFAULTS ----------------

if "is_admin" not in st.session_state:
    st.session_state.is_admin = False

if "show_support_form" not in st.session_state:
    st.session_state.show_support_form = False


# ---------------- ADMIN AUTHENTICATION ----------------

def verify_admin(username, password):
    try:
        correct_username = st.secrets["ADMIN_USERNAME"]
        correct_password = st.secrets["ADMIN_PASSWORD"]
    except Exception:
        return False

    username_valid = hmac.compare_digest(
        str(username),
        str(correct_username)
    )

    password_valid = hmac.compare_digest(
        str(password),
        str(correct_password)
    )

    return username_valid and password_valid


# ---------------- DOCUMENT MANAGEMENT ----------------

def get_document_files():
    if not DOCUMENT_FOLDER.exists():
        return []

    return [
        file for file in DOCUMENT_FOLDER.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".pdf", ".txt"]
        and file.stat().st_size > 0
    ]


def has_documents():
    return len(get_document_files()) > 0


# ---------------- RAG ENGINE ----------------

@st.cache_resource
def get_engine():
    return RAGEngine(
        document_folder=str(DOCUMENT_FOLDER)
    )


# ---------------- HUMAN SUPPORT TICKET SYSTEM ----------------

def create_support_ticket(name, email, phone, category, issue):
    ticket_id = "AXIS-" + uuid.uuid4().hex[:8].upper()

    ticket = {
        "Ticket ID": ticket_id,
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Name": name,
        "Email": email,
        "Phone": phone,
        "Category": category,
        "Issue": issue,
        "Status": "Pending"
    }

    file_exists_and_not_empty = (
        SUPPORT_TICKET_FILE.exists()
        and SUPPORT_TICKET_FILE.stat().st_size > 0
    )

    with open(
        SUPPORT_TICKET_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(ticket.keys())
        )

        if not file_exists_and_not_empty:
            writer.writeheader()

        writer.writerow(ticket)

    return ticket_id


def is_valid_email(email):
    return bool(
        re.fullmatch(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            email.strip()
        )
    )


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FC;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #123B70;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
}

div[data-testid="stChatMessage"] {
    background-color: white;
    border-radius: 15px;
    padding: 15px;
    border: 1px solid #E2E8F0;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid #D5DFEF;
    background-color: white;
    color: #123B70;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #E7EFFB;
    border-color: #123B70;
}

section[data-testid="stSidebar"] {
    background-color: #EAF0FA;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DATABASE ----------------

initialize_database()

# Delete chat sessions older than 30 days
delete_old_chats()

if "current_session" not in st.session_state:
    st.session_state.current_session = create_session()


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🏦 Axis Bank")
    st.caption("AI Customer Support Assistant")
    st.divider()

    # ---------------- ADMIN LOGIN ----------------

    st.markdown("### 🔐 Administrator Login")

    if not st.session_state.is_admin:
        with st.form("admin_login_form"):
            admin_username = st.text_input("Admin Username")

            admin_password = st.text_input(
                "Admin Password",
                type="password"
            )

            login_button = st.form_submit_button(
                "Admin Login",
                use_container_width=True
            )

        if login_button:
            if verify_admin(admin_username, admin_password):
                st.session_state.is_admin = True
                st.success("Administrator login successful!")
                st.rerun()
            else:
                st.error(
                    "Invalid administrator credentials. "
                    "Check that ADMIN_USERNAME and ADMIN_PASSWORD "
                    "are configured in Streamlit secrets."
                )

    else:
        st.success("Administrator Logged In")

        if st.button("Admin Logout", use_container_width=True):
            st.session_state.is_admin = False
            st.rerun()

    st.divider()

    # ---------------- NEW CONVERSATION ----------------

    if st.button("➕ New Conversation", use_container_width=True):
        st.session_state.current_session = create_session()
        st.session_state.show_support_form = False
        st.rerun()

    # ---------------- CHAT HISTORY ----------------

    st.markdown("### 💬 Chat History")

    sessions = get_sessions()

    session_options = {
        session_id: title
        for session_id, title in sessions
    }

    session_ids = list(session_options.keys())

    if session_ids:
        selected_session = st.selectbox(
            "Previous conversations",
            options=session_ids,
            index=(
                session_ids.index(st.session_state.current_session)
                if st.session_state.current_session in session_ids
                else 0
            ),
            format_func=lambda x: session_options[x]
        )

        if selected_session != st.session_state.current_session:
            st.session_state.current_session = selected_session
            st.session_state.show_support_form = False
            st.rerun()

    st.divider()

    # ---------------- ADMIN DOCUMENT UPLOAD ----------------

    if st.session_state.is_admin:
        st.markdown("### 📂 Knowledge Base Management")

        uploaded_files = st.file_uploader(
            "Upload banking documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="admin_document_upload"
        )

        if st.button("Add Documents", use_container_width=True):
            if uploaded_files:
                DOCUMENT_FOLDER.mkdir(
                    parents=True,
                    exist_ok=True
                )

                saved_count = 0

                for uploaded_file in uploaded_files:
                    safe_name = Path(uploaded_file.name).name
                    file_path = DOCUMENT_FOLDER / safe_name

                    file_path.write_bytes(
                        uploaded_file.getvalue()
                    )

                    saved_count += 1

                # Clear cached RAG engine to reload documents
                get_engine.clear()

                st.success(
                    f"{saved_count} document(s) uploaded successfully!"
                )

                st.rerun()

            else:
                st.warning(
                    "Please select at least one PDF or TXT document."
                )

    else:
        st.caption(
            "Document management is available only to authorized administrators."
        )

    # ---------------- KNOWLEDGE BASE STATUS ----------------

    st.divider()
    st.markdown("### 📊 Knowledge Base Status")

    document_files = get_document_files()

    if document_files:
        st.success(
            f"{len(document_files)} document(s) detected"
        )

        st.caption(
            f"Total documents: {len(document_files)}"
        )

        # Only administrators can see document names
        if st.session_state.is_admin:
            with st.expander("View uploaded documents"):
                for file in document_files:
                    st.write(f"📄 {file.name}")

    else:
        st.warning("No documents uploaded yet")

    st.divider()
    st.caption("Phase 1 | Debit Card & ATM Services")


# ---------------- MAIN DASHBOARD ----------------

st.markdown(
    '<div class="main-title">🏦 Axis Bank AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your smart assistant for debit card and ATM support'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("💳 Debit Card Support")

with col2:
    st.info("🔐 Secure Banking Guidance")

with col3:
    st.info("📚 Document-Based Answers")

st.warning(
    "Secure Banking Support: "
    "For your security, never share your PIN, OTP, or passwords."
)


# ---------------- CONTACT CUSTOMER SUPPORT BUTTON ----------------

if st.button(
    "👨‍💼 Contact Customer Support",
    use_container_width=True
):
    st.session_state.show_support_form = True
    st.rerun()


# ---------------- CHAT HISTORY DISPLAY ----------------

messages = get_messages(
    st.session_state.current_session
)

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            sources = message.get("sources") or []

            if sources:
                with st.expander("📚 View Source Citations"):
                    for source in sources:
                        st.markdown(
                            f"**{source.get('citation', 'Source')}**"
                        )

                        st.write(
                            f"Document: {source.get('document', 'N/A')}"
                        )

                        st.write(
                            f"Location: {source.get('location', 'N/A')}"
                        )

                        st.write(
                            f"Relevance score: {source.get('relevance', 'N/A')}"
                        )

                        st.divider()

            # ---------------- FEEDBACK SYSTEM ----------------

            if message.get("feedback"):
                st.caption(
                    f"Your feedback: {message['feedback']}"
                )

            else:
                f1, f2 = st.columns(2)

                with f1:
                    if st.button(
                        "👍 Helpful",
                        key=f"good_{message['id']}"
                    ):
                        save_feedback(
                            message["id"],
                            "Helpful"
                        )

                        st.rerun()

                with f2:
                    if st.button(
                        "👎 Not Helpful",
                        key=f"bad_{message['id']}"
                    ):
                        save_feedback(
                            message["id"],
                            "Not Helpful"
                        )

                        st.rerun()


# ---------------- HUMAN CUSTOMER SUPPORT FORM ----------------

if st.session_state.show_support_form:
    st.divider()
    st.markdown("## 👨‍💼 Human Customer Support")

    st.info(
        "Our AI assistant could not fully resolve your issue, "
        "or you requested human assistance. Submit this form "
        "to create a support ticket."
    )

    with st.form("human_support_form"):
        customer_name = st.text_input("Full Name")

        customer_email = st.text_input("Email Address")

        customer_phone = st.text_input(
            "Mobile Number",
            help="Enter a contact number where the support team can reach you."
        )

        issue_category = st.selectbox(
            "Select Issue Category",
            [
                "Debit Card Issue",
                "ATM Transaction Issue",
                "Card Blocking",
                "Debit Card PIN",
                "Transaction Declined",
                "Other Banking Issue"
            ]
        )

        issue_description = st.text_area(
            "Describe Your Issue",
            placeholder="Please explain your issue..."
        )

        st.caption(
            "Never enter your card number, PIN, OTP, CVV, "
            "password, or other confidential banking credentials."
        )

        submit_ticket = st.form_submit_button(
            "Submit Support Request",
            use_container_width=True
        )

    if submit_ticket:
        if not all([
            customer_name.strip(),
            customer_email.strip(),
            customer_phone.strip(),
            issue_description.strip()
        ]):
            st.error("Please fill in all required fields.")

        elif not is_valid_email(customer_email):
            st.error("Please enter a valid email address.")

        elif not customer_phone.strip().replace("+", "").replace(" ", "").isdigit():
            st.error("Please enter a valid mobile number.")

        else:
            try:
                ticket_id = create_support_ticket(
                    customer_name.strip(),
                    customer_email.strip(),
                    customer_phone.strip(),
                    issue_category,
                    issue_description.strip()
                )

                st.session_state.last_ticket_id = ticket_id
                st.session_state.show_support_form = False

                st.rerun()

            except Exception:
                st.error(
                    "We could not save your support request. "
                    "Please try again later."
                )


# ---------------- TICKET CONFIRMATION ----------------

if "last_ticket_id" in st.session_state:
    st.divider()

    st.success(
        "Your support request has been submitted successfully!"
    )

    st.markdown(
        f"### Support Ticket ID: `{st.session_state.last_ticket_id}`"
    )

    st.info(
        "Your request has been recorded with Pending status. "
        "This demo stores the ticket locally for support-team follow-up."
    )

    if st.button("Close Confirmation"):
        del st.session_state.last_ticket_id
        st.rerun()


# ---------------- SUGGESTED QUESTIONS ----------------

if not messages:
    st.markdown("👋 Welcome! How can I help you?")
    st.write("Choose a question to get started:")

    suggestions = [
        "How do I block my lost debit card?",
        "How can I generate my debit card PIN?",
        "Why is my ATM transaction declined?",
        "What should I do if my card is stolen?",
        "How can I protect my debit card?",
        "What are the ATM withdrawal limits?"
    ]

    col1, col2 = st.columns(2)

    for i, suggestion in enumerate(suggestions):
        with (col1 if i % 2 == 0 else col2):
            if st.button(
                suggestion,
                key=f"suggestion_{i}",
                use_container_width=True
            ):
                st.session_state.pending_question = suggestion
                st.rerun()


# ---------------- CUSTOMER QUESTION ----------------

question = st.chat_input(
    "Ask me about debit cards and ATM services..."
)

if not question:
    question = st.session_state.pop(
        "pending_question",
        None
    )


# ---------------- PROCESS QUESTION ----------------

if question:

    # STEP 1: SAVE CUSTOMER QUESTION

    save_message(
        st.session_state.current_session,
        "user",
        question
    )

    # STEP 2: CHECK DOCUMENTS

    if not has_documents():
        answer = BANKING_KB_UNAVAILABLE_MESSAGE

        save_message(
            st.session_state.current_session,
            "assistant",
            answer,
            []
        )

        st.session_state.show_support_form = True
        st.rerun()

    # STEP 3: CALL RAG ENGINE

    try:
        with st.spinner("Searching banking documents..."):
            engine = get_engine()
            result = engine.ask_question(question)

        # STEP 4: CHECK WHETHER QUESTION IS OUT OF CONTEXT

        if result.get("out_of_context", False):
            answer = OUT_OF_CONTEXT_MESSAGE
            sources = []

            # Automatically display human support form
            st.session_state.show_support_form = True

        else:
            answer = result.get(
                "answer",
                "Sorry, I could not generate an answer. Please contact customer support."
            )

            sources = result.get("sources", [])

            # Treat blank answer as unsuccessful response
            if not str(answer).strip():
                answer = (
                    "Sorry, I could not generate an answer. "
                    "Please contact human customer support."
                )

                st.session_state.show_support_form = True

        # STEP 5: SAVE ASSISTANT RESPONSE

        save_message(
            st.session_state.current_session,
            "assistant",
            answer,
            sources
        )

        st.rerun()

    except Exception:
        answer = (
            "We are sorry! We are unable to process your request "
            "at the moment. Please contact our human customer "
            "support team for further assistance."
        )

        save_message(
            st.session_state.current_session,
            "assistant",
            answer,
            []
        )

        st.session_state.show_support_form = True
        st.rerun()
