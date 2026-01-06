import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import pandas as pd


load_dotenv()

loader = PyPDFLoader("Corporate_Leave_Policy.pdf")
pdf_pages = loader.load()
# print(pdf_pages[0])
print(len(pdf_pages))

chunk_size = 1024
chunk_overlap = 200
splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap =chunk_overlap
)
chunked_docs = splitter.split_documents(pdf_pages)
print(len(chunked_docs))
#We need to install sentence-transformers package to use embeddings
embeddingModel = HuggingFaceEmbeddings(model_name='intfloat/multilingual-e5-small')
# print(embeddingModel.embed_query("I am suriya Ganesh"))

# Hierarical Navigable Small World - HNSW
persist_directory = "/db/chroma"
vectorDB = Chroma.from_documents(
    documents=chunked_docs,
    embedding=embeddingModel,
    persist_directory=persist_directory
)
question = "Do employee on probation period can take leave ?"
# This is one of the way to search
# print(vectorDB.similarity_search_with_score(query=question,k=3))
docs = vectorDB.similarity_search_with_score(query=question,k=3)
# Optimal way to search
# print(vectorDB.max_marginal_relevance_search(query=question,k=3,fetch_k=10))

#Create DataFrame using pandas
_docs = pd.DataFrame([(question,doc[0].page_content,doc[0].metadata.get('source'),doc[0].metadata.get('page'),doc[1]) for doc in docs],\
                     columns=['query','paragraph','document','page_number','relevant_score'])
context = "/n/n".join(_docs['paragraph'])

# Usage of LLM Model with System Prompt, Content(Human Message + Context retrived by rag)
os.environ["GROQ_API_KEY"]= os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_tokens=None,
)

system_prompt = """
You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.
"""

system_message = [SystemMessage(content=system_prompt)]

human_message = [HumanMessage(content=context+question)]

result = llm.invoke(system_message+human_message)

print(result.content)
