import streamlit as st

st.set_page_config(page_title="Streamlit Test", layout="centered")
st.title("✅ Streamlit Test Page")
st.write("If you can see this message, Streamlit is working correctly!")

number = st.slider("Select a number", 1, 10, 5)
st.write("You selected:", number)
