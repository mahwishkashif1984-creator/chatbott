import streamlit as st
from dotenv import load_dotenv # load .env into os.environ
import os
from langchain_groq import ChatGroq # groq llm integration
from langchain.memory import ConversationBufferMemory # memory backend for chat
from langchain.chains import ConversationChain # it wires LLM + memory
# load api key

load_dotenv() # read .env file

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

## Streamlit
st.set_page_config(page_title=" 💬 Conversational Chatbot") # title in browser tab 

st.title("💬👏 Conversational Chatbot with Message History") # app header

st.write(" 🤖🤷‍♂️ My chatbot is amazing let me show u👇👇👇")

model_name = st.sidebar.selectbox("select groq model", ["gemma2-9b-it" , "deepseek-r1-distill-llama-70b" , "openai/gpt-oss-120b"])

temperature = st.sidebar.slider("temprature",0.0,1.0,1.7)

max_tokens = st.sidebar.slider("max tokens", 100,350,200)

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.chat_input("You: ") 

if user_input:
    st.session_state.history.append(("user", user_input))

    llm = ChatGroq(model_name=model_name,temperature=temperature,max_tokens=max_tokens)
    
    conv = ConversationChain(llm=llm,memory=st.session_state.memory,verbose=True)

    ai_response = conv.predict(input=user_input)

    st.session_state.history.append(("assistant",ai_response))

for role, text in st.session_state.history:
    if role == "user":
        st.chat_message("user").write(text) 
    else:
        st.chat_message("assistant").write(text)
st.write("I m using three best models", ["gemma2-9b-it" , "deepseek-r1-distill-llama-70b" , "openai/gpt-oss-120b",])

if st.button("Send balloons!"):
    st.balloons()

       

