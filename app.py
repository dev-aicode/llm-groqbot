# Simple Chat Assistant with memory using Groq and Streamlit
# Simple and beginner friendly

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Page Configuration that will be shown in the tab
st.set_page_config(page_title="GroqBot", page_icon="🚀", layout="centered")

# Title
st.title("Chat with GroqBot using Langchain")
#markdown support Subheading
st.markdown(""" Highlights
- ⚡ Ultra-fast Groq Inference  
- 🔎 LangChain based chatbot
- 🔗 4 Model Integrated            """)

# Edit , Manage or Create Sidebar
with st.sidebar:
    st.header("Settings")    #sidebar header set 

    api_key = st.text_input(   #takes api key as hidden input 
        "Groq API key",
        type="password",
        help="Get  API key at console.groq.com"
    )

    model_name = st.selectbox(  #Select model name from user in model_name
        "Model",
        ["llama-3.1-8b-instant", "groq/compound", "openai/gpt-oss-20b","qwen/qwen3-32b"],
        index=0
    )

    if st.button("Clear Chat"): #Creates Clear Chat Button
        st.session_state.messages = []  #clear everything from session state memory of streamlit
        st.rerun()  #for restart from top to bottom

# Initialize chat history
#Streamlit reruns your script from top to bottom every time:
#you click a button
#you type in a text input
#the page refreshes
#Without st.session_state, all variables would reset every time 😵
#So this line is protecting your chat history from getting erased.

if "messages" not in st.session_state:   #messages created to store caht history  
    st.session_state.messages = []

# Initialize LLM Chain
@st.cache_resource    #Streamlit decorator , caches the expensive objects
def get_chain(api_key, model_name):
    if not api_key:
        return None

    llm = ChatGroq(   #ChatGroq=Lancgchain wrapper that lets langchain talk to groq model
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.0, #COntrol model behaviour like factual or exploratory
        streaming=True
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an AI assistant powered by Groq. "
         "Answer all questions in short , concise and fact based . Keep English simple so that the user can understand easily"),
        ("user", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()
    return chain

# Get chain
chain = get_chain(api_key, model_name)

if not chain:
    st.warning("Please enter Groq API key in the sidebar to start Chatting")
    st.markdown("Get your API key at console.groq.com")

else:
    # Display chat history
    for message in st.session_state.messages:  #for loop-replay memory,st.chat_message- draw bubbles, st.write- show text
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Chat input
    if question := st.chat_input("Ask me anything"):  #when user types- store the mesasage in question
        # Store user message
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):  #display user bubble
            st.write(question)   #display user question

        # Generate response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            try:
                for chunk in chain.stream({"question": question}):
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")

                message_placeholder.markdown(full_response)

                # Store assistant message
                st.session_state.messages.append(
                    {"role": "assistant", "content": full_response}
                )

            except Exception as e:
                st.error(f"Error: {str(e)}")

                #Catches: API issues,Network errors,Model errors and Prevents app from crashing 💪



