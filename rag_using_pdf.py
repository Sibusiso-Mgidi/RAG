# 1. Import libraries.
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_community.document_loaders import DirectoryLoader

DATA_PATH = r"./data"

def load_documents():
    loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

    # return all_documents

def generate_vector_db():
    
  
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 300,
        chunk_overlap = 100,
        length_function = len,
        add_start_index = True,
    )
    documents = load_documents()
    #documents = list[documents]
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} pages into {len(chunks)} chunks.")

    # Converts the text into vector embeddings (numerical representations).
    embedding = FastEmbedEmbeddings()

    ## creates vector databases/store local disk
    Chroma.from_documents(documents=chunks, embedding=embedding, persist_directory="./sql_chroma_db")

    print(f"Saved {len(chunks)} chunks to a Chroma DB.") 


generate_vector_db()


def rag_pipeline():
    """
    Builds the RAG Pipeline
    """

    # Load the LLM. Uses Ollama locally. This is an answer generator.
    model = ChatOllama(model="mistral")

    # Creates a prompt template for the LLM. This prevents the model from hallucinating.
    prompt = PromptTemplate.from_template(
        """
        <s> [Instructions] You are a friendly assistant. Answer the question based only on the following context. 
        If you don't know the answer, then reply,No Context available for this question {input}. [/Instructions] </s> 
        [Instructions] Question: {input} 
        Context: {context} 
        Answer: [/Instructions]
        """
    )

    # Converts the text into vector embeddings (numerical representations).
    ## These embeddings allow semantic similarity search in the vector DB.
    embedding = FastEmbedEmbeddings()

    # Loads a vector databases where we already saved documents chunks and embeddings.
    vector_store = Chroma(persist_directory="./sql_chroma_db", embedding_function=embedding)

    # k=3 fetch up to 3 most similar chunks per query.
    # score_threshold = 0.5 ignore chunks below a similarity score of 0.5 (low relevance).
    ## ensures only meaningful context is passed to the LLM.
    retriever = vector_store.as_retriever(
        search_type = "similarity_score_threshold", # consider other options. 
        search_kwargs = {"k":3, 
                          "score_threshold":0.5,},

    )

    # A document chain takes retrieved chunks + formats them into the prompt.
    document_chain = create_stuff_documents_chain(model, prompt)

    # uses Ollama to generate a response.
    chain = create_retrieval_chain(retriever,document_chain)

    return chain


# 4. Ask questions to get the relevant information from the document
def ask_questions(query: str):
    """
    Accepts a question.
    Passes it through the RAG pipeline.
    Prints both the ANSWER and the document source(s) used to support the answer. 
    """

    rag_pipe = rag_pipeline()

    result = rag_pipe.invoke({"input": query})
    
    print(result["answer"])
    for doc in result['context']:
        print("Source: ", doc.metadata["source"])

ask_questions("What is a vested component ?")
    