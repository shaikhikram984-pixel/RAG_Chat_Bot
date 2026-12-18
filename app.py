from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore
import streamlit as st
from time import sleep


## documnet loadeing 

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []
    
def document_process(path):

    loader = PyPDFLoader(path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    docs = splitter.split_documents(docs)



    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview"
    )

    vector_db = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings
    )
    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True



## document uploading 


st.subheader("Document Upload and Chat with LLM")

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False


if not st.session_state.document_uploaded:
    file = st.file_uploader(label="Upload a PDF document", type="pdf")
    if file:
        with open("uploaded_document.pdf", "wb") as f:
            f.write(file.getvalue())

        with st.spinner("Processing document..."):
            document_process("./uploaded_document.pdf")

        st.markdown("Document uploaded and processed successfully!")
        sleep(2)
        st.rerun()

## chat ui 
if st.session_state.document_uploaded and st.session_state.vector_db:
    for oneMessage in st.session_state.messages:
        role = oneMessage["role"]
        content = oneMessage["content"]
        
        st.chat_message(role).markdown(content)


    query = st.chat_input("Ask a question about the document:")
    if query:

        st.session_state.messages.append({"role": "user", "content": query})
        st.chat_message("user").markdown(query)
        documents = st.session_state.vector_db.similarity_search(query)
        context = ""

        for doc in documents:
            context += doc.page_content + "\n\n"

        prompt = f"""Answer the question based on the context below Context: {context}  Question: {query}:"""
        result = llm.invoke(prompt)

        answer = result.text
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.chat_message("assistant").markdown(answer)







