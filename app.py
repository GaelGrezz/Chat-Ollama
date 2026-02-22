import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

print("Cargando documentos")

loader = DirectoryLoader(
    path="./mis_documentos", 
    glob="**/*.pdf",
    loader_cls=PyPDFLoader)

docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 800,
    chunk_overlap=100
)

splits = text_splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="embeddinggemma:300m")

vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)

system_prompt = (
    "Eres un asistente experto. Usa el contexto: {context} "
    "Escapa los carácteres que tegan relación a markdown y los íconos, toma importancia al contenido, código y explicaciones."
    "Si la pregunta no tiene relación a los PDF, ignórala y responde exactamente: No tengo información que compartirte con relación a esa pregunta."
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

llm = Ollama(model="gemma:2b")

combine_docs_chain = create_stuff_documents_chain(llm, prompt)

rag_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)

user_input = input("Hazme una pregunta sobre FastAPI: \n")
response = rag_chain.invoke({"input": user_input})

print("\n--Resultado--")
print(response["answer"])