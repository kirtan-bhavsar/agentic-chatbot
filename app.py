# from chatbot_db import chatbot, get_all_threads
from backend import chatbot, get_all_threads, ingest_doc
from uuid import uuid4
from pathlib import Path
import json
from langchain.messages import HumanMessage,AIMessage,ToolMessage
from langgraph.types import Command
from langgraph.errors import GraphInterrupt
import streamlit as st
from rich import print

APP_DIR = Path(__file__).resolve().parent;
UPLOAD_DIR = APP_DIR / "uploads";
SOURCES_PATH = APP_DIR / "indexed_sources.json";

def load_indexed_files():
    if not SOURCES_PATH.exists():
        return [];
    try:
        names = json.loads(SOURCES_PATH.read_text(encoding="utf-8"));
    except (OSError, json.JSONDecodeError):
        return [];
    if not isinstance(names, list):
        return [];
    return [str(name) for name in names];

# variables : 
#  - message_history
#  - thread_id
#  - chat_threads

def create_thread_id():
    thread_id = str(uuid4());
    return thread_id

def add_thread_id(thread_id):
    if thread_id not in st.session_state["chat_threads"]: 
        st.session_state["chat_threads"].append(thread_id);

st.title("Agentic Chatbot with Langgraph");

st.sidebar.title("My Conversations");

if st.sidebar.button("New Chat"):
    thread_id = create_thread_id();
    add_thread_id(thread_id=thread_id);
    st.session_state["thread_id"] = thread_id;
    st.session_state["message_history"] = [];
    st.rerun();


if "message_history" not in st.session_state:
    st.session_state["message_history"] = [];

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = create_thread_id();

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads();

if "indexed_files" not in st.session_state:
    st.session_state["indexed_files"] = load_indexed_files();

if st.session_state["thread_id"] not in st.session_state["chat_threads"]:
    add_thread_id(st.session_state["thread_id"]);

def save_upload(uploaded_file):
    UPLOAD_DIR.mkdir(exist_ok=True);
    safe_name = Path(uploaded_file.name).name;
    destination = UPLOAD_DIR / f"{uuid4().hex}_{safe_name}";
    destination.write_bytes(uploaded_file.getbuffer());
    return destination;

def index_uploads(uploaded_files):
    names = [];
    for uploaded_file in uploaded_files:
        path = save_upload(uploaded_file);
        ingest_doc(str(path));
        names.append(Path(uploaded_file.name).name);
    names = names[-1:];
    st.session_state["indexed_files"] = names;
    SOURCES_PATH.write_text(json.dumps(names), encoding="utf-8");
    show_indexed_files();
    return names;

def get_config():
    return {
            "configurable":{"thread_id":st.session_state["thread_id"]},
            "metadata":{"thread_id":st.session_state["thread_id"]},
            "run_name":"chat_trace"
    }

def interrupt_question(interrupt):
    value = getattr(interrupt, "value", interrupt);
    return value if isinstance(value, str) else str(value);

def read_interrupt():
    try:
        snapshot = chatbot.get_state(config=get_config());
    except Exception:
        return "";
    interrupts = getattr(snapshot, "interrupts", ()) or ();
    if not interrupts:
        return "";
    return interrupt_question(interrupts[0]);

def chunk_text(content):
    if isinstance(content, str):
        return content;
    if isinstance(content, list):
        parts = [];
        for block in content:
            if isinstance(block, str):
                parts.append(block);
            elif isinstance(block, dict):
                parts.append(block.get("text") or "");
        return "".join(parts);
    return "";

def tool_label(finished, running=None):
    running = running or [];
    parts = [];
    if finished:
        parts.append("Used " + ", ".join(f"`{name}`" for name in finished));
    if running:
        parts.append("Calling " + ", ".join(f"`{name}`" for name in running) + "...");
    return " · ".join(parts);

def remember_tool(tool_call, seen_tool_ids, running_tools):
    if not isinstance(tool_call, dict):
        return False;
    name = tool_call.get("name");
    if not name:
        return False;
    tool_id = tool_call.get("id");
    if tool_id:
        if tool_id in seen_tool_ids:
            return False;
        seen_tool_ids.add(tool_id);
    elif name in running_tools:
        return False;
    running_tools.append(name);
    return True;

def render_tool_status(tool_slot, state, finished_tools, running_tools):
    state["saw_tool"] = True;
    label = tool_label(finished_tools, running_tools);
    tool_state = "running" if running_tools else "complete";
    if state["status"] is None:
        with tool_slot:
            state["status"] = st.status(label, state=tool_state, expanded=False, type="compact");
    else:
        state["status"].update(label=label, state=tool_state);

def stream_assistant(graph_input):
    with st.chat_message("assistant"):
        tool_slot = st.empty();
        text_slot = st.empty();
        state = {"status": None, "saw_tool": False};
        seen_tool_ids = set();
        finished_ids = set();
        running_tools = [];
        finished_tools = [];
        ai_message = "";

        with tool_slot:
            state["status"] = st.status("Thinking...", expanded=False, type="compact");

        stream = [];
        try:
            stream = chatbot.stream(
                graph_input,
                config=get_config(),
                stream_mode="messages"
            );
        except GraphInterrupt:
            stream = [];
        except Exception as error:
            ai_message = str(error);
            text_slot.text(ai_message);

        try:
            for chunk, metadata in stream:
                if isinstance(chunk, AIMessage):
                    tool_chunks = [
                        tool_call for tool_call in (getattr(chunk, "tool_call_chunks", None) or [])
                        if isinstance(tool_call, dict)
                    ];
                    if tool_chunks:
                        announced = False;
                        for tool_call in tool_chunks:
                            announced = remember_tool(tool_call, seen_tool_ids, running_tools) or announced;
                        if announced:
                            render_tool_status(tool_slot, state, finished_tools, running_tools);
                    else:
                        announced = False;
                        for tool_call in getattr(chunk, "tool_calls", None) or []:
                            announced = remember_tool(tool_call, seen_tool_ids, running_tools) or announced;
                        if announced:
                            render_tool_status(tool_slot, state, finished_tools, running_tools);

                    content = chunk_text(chunk.content);
                    if content:
                        if not state["saw_tool"] and state["status"] is not None:
                            tool_slot.empty();
                            state["status"] = None;
                        ai_message += content;
                        text_slot.text(ai_message);

                elif isinstance(chunk, ToolMessage):
                    tool_id = getattr(chunk, "tool_call_id", None);
                    if tool_id and tool_id in finished_ids:
                        continue;
                    if tool_id:
                        finished_ids.add(tool_id);
                    name = getattr(chunk, "name", None);
                    if name and name in running_tools:
                        running_tools.remove(name);
                    elif running_tools and not name:
                        name = running_tools.pop(0);
                    if name:
                        finished_tools.append(name);
                    render_tool_status(tool_slot, state, finished_tools, running_tools);
        except GraphInterrupt:
            pass;
        except Exception as error:
            ai_message = str(error);
            text_slot.text(ai_message);

        still_running = list(running_tools);
        if read_interrupt() and still_running:
            if state["status"] is not None:
                state["status"].update(label="Waiting for confirmation", state="running");
        elif running_tools:
            finished_tools.extend(running_tools);
            running_tools.clear();
            render_tool_status(tool_slot, state, finished_tools, running_tools);
        elif state["status"] is not None and not state["saw_tool"]:
            tool_slot.empty();

        return ai_message, finished_tools, still_running;

def record_turn(ai_message, finished_tools, running_tools):
    question = read_interrupt();
    tools = list(finished_tools);
    entry = {
        "role":"assistant",
        "content":ai_message
    };
    if question:
        for name in running_tools:
            if name not in tools:
                tools.append(name);
        if not ai_message:
            entry["content"] = question;
            question = "";
    elif running_tools:
        tools.extend(running_tools);
    if tools:
        entry["tools"] = tools;
        if read_interrupt():
            entry["waiting"] = True;
    if entry["content"] or entry.get("tools"):
        st.session_state["message_history"].append(entry);
    if question:
        st.session_state["message_history"].append({
            "role":"assistant",
            "content":question,
            "waiting":True,
        });
    return bool(read_interrupt());

indexed_slot = st.sidebar.empty();

def show_indexed_files():
    indexed_slot.empty();
    if not st.session_state["indexed_files"]:
        return;
    with indexed_slot.container():
        st.caption("Indexed PDFs");
        for name in st.session_state["indexed_files"]:
            st.text(name);

show_indexed_files();

for thread in st.session_state["chat_threads"][::-1]:

    if st.sidebar.button(thread):
        st.session_state["chat_threads"] = get_all_threads();
        st.session_state["thread_id"] = thread;
        st.session_state["message_history"] = [];

        message_history = chatbot.get_state(config=get_config());
        print(f"Message History for {st.session_state["thread_id"]}")
        print(f"{message_history}");
        # for message in message_history.values['messages']:
        if message_history.values.get('messages'):
                pending_tools = [];
                for message in message_history.values['messages']:
                    if isinstance(message,HumanMessage):
                        pending_tools = [];
                        content = chunk_text(message.content);
                        if content.startswith("These PDFs were just indexed"):
                            content = content.split("\n", 1)[-1];
                        st.session_state["message_history"].append({
                            "role":"user",
                            "content":content
                        })
                    elif isinstance(message,AIMessage):
                        for tool_call in getattr(message, "tool_calls", None) or []:
                            name = tool_call.get("name") if isinstance(tool_call, dict) else None;
                            if name:
                                pending_tools.append(name);
                        text = chunk_text(message.content);
                        if text:
                            entry = {
                                "role":"assistant",
                                "content":text
                            };
                            if pending_tools:
                                entry["tools"] = pending_tools;
                                pending_tools = [];
                            st.session_state["message_history"].append(entry);
                    else :
                        continue;
                if pending_tools:
                    st.session_state["message_history"].append({
                        "role":"assistant",
                        "content":"",
                        "tools":pending_tools
                    });
        else:
            continue;

        question = read_interrupt();
        if question:
            st.session_state["message_history"].append({
                "role":"assistant",
                "content":question,
                "waiting":True,
            });

        st.rerun();


pending_question = read_interrupt();

prompt = st.chat_input(
    "Confirm the purchase above" if pending_question else "Type here or attach a PDF...",
    accept_file="multiple",
    file_type=["pdf"],
    disabled=bool(pending_question),
);

for message in st.session_state["message_history"]:

    # Create either a user chat bubble or assistant chat bubble
    with st.chat_message(message["role"]):

        files = message.get("files") or [];
        if files:
            st.caption("Attached: " + ", ".join(files));

        tools = message.get("tools") or [];
        if message.get("waiting"):
            st.status("Waiting for confirmation", state="running", expanded=False, type="compact");
        elif tools:
            st.status(tool_label(tools), state="complete", expanded=False, type="compact");

        # Display the message content
        if message["content"]:
            st.text(message["content"])


user_text = (prompt.text or "").strip() if prompt else "";
uploaded_files = list(prompt.files or []) if prompt else [];

choice = None;
if pending_question:
    yes_col, no_col, _spacer = st.columns([1, 1, 4]);
    if yes_col.button("Yes", key=f"hitl_yes_{st.session_state['thread_id']}"):
        choice = "yes";
    if no_col.button("No", key=f"hitl_no_{st.session_state['thread_id']}"):
        choice = "no";

if choice:
    shown_choice = "Yes" if choice == "yes" else "No";
    st.session_state["message_history"].append({
        "role":"user",
        "content":shown_choice
    });
    with st.chat_message("user"):
        st.text(shown_choice);
    ai_message, finished_tools, running_tools = stream_assistant(Command(resume=choice));
    record_turn(ai_message, finished_tools, running_tools);
    st.rerun();

if pending_question and (user_text or uploaded_files):
    st.warning("Confirm the purchase before sending another message.");
    st.stop();

if user_text or uploaded_files:
    file_names = [Path(uploaded_file.name).name for uploaded_file in uploaded_files];
    display = user_text if user_text else "Uploaded " + ", ".join(file_names);
    user_entry = {
        "role":"user",
        "content":display
    };
    if file_names:
        user_entry["files"] = file_names;
    st.session_state["message_history"].append(user_entry);

    # show it in a seperate thing
    with st.chat_message("user"):
        if file_names:
            st.caption("Attached: " + ", ".join(file_names));
        st.text(display);

    indexed = True;
    if uploaded_files:
        with st.spinner("Reading and indexing the PDF..."):
            try:
                file_names = index_uploads(uploaded_files);
            except Exception as error:
                indexed = False;
                error_text = f"Could not index the PDF: {error}";
                with st.chat_message("assistant"):
                    st.text(error_text);
                st.session_state["message_history"].append({
                    "role":"assistant",
                    "content":error_text
                });

    if indexed and uploaded_files and not user_text:
        notice = "Indexed " + ", ".join(file_names) + ". Ask a question about the document.";
        with st.chat_message("assistant"):
            st.text(notice);
        st.session_state["message_history"].append({
            "role":"assistant",
            "content":notice
        });

    if not indexed or not user_text:
        st.stop();

    model_text = user_text;
    if file_names:
        model_text = (
            "These PDFs were just indexed and can be searched with the document tool: "
            + ", ".join(file_names)
            + ".\n"
            + user_text
        );

    ai_message, finished_tools, running_tools = stream_assistant(
        {"messages":[HumanMessage(content=model_text)]}
    );
    if record_turn(ai_message, finished_tools, running_tools):
        st.rerun();

