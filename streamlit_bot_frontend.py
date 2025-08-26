import streamlit as st
from streamlit_bot_backend import chatbot
from langchain_core.messages import BaseMessage,HumanMessage

CONFIG={'configurable':{'thread_id':'thread-1'}}

#session state ki zarurat esliye padti h kuki streamlit m har click se pura page refresh hota h aur shuru se load hota h but session state ka
#content hard refresh se hi hota h
if 'message_history' not in st.session_state:
    st.session_state['message_history']=[]

for messages in st.session_state['message_history']:
    with st.chat_message(messages['role']):
        st.text(messages['content'])    
user_input=st.chat_input('Type here')
if user_input:
    st.session_state['message_history'].append({'role':'user','content':user_input})
    with st.chat_message('user'):
        st.text(user_input)


    with st.chat_message('assistant'):

        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config= {'configurable': {'thread_id': 'thread-1'}},
                stream_mode= 'messages'
            )
        )

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})    
