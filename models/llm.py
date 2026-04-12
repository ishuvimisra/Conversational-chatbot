from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

def create_vectorstore(chunks, model_name):
    print("Initializing embedding model (this downloads a tiny model the first time)...")
    # We use a fast, lightweight, open-source embedding model that runs locally
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print(f"Baking {len(chunks)} chunks into the Chroma vector database...")
    # Create an in-memory vector database
    vectorstore = Chroma.from_texts(texts=chunks, embedding=embeddings)
    print("Vector database created successfully.")
    
    return vectorstore

def create_qa_chain(vectorstore, model_name):
    print(f"Waking up Ollama with model: '{model_name}'...")
    # Connect to your local Ollama instance
    llm = Ollama(model=model_name)
    
    # Create the retrieval chain that links the LLM to the database
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}) # Retrieve the top 3 most relevant chunks
    )
    print("QA Chain is locked and loaded.")
    
    return qa_chain