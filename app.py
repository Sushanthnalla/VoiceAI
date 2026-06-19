from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from stt import listen
from tts import speak
import threading
import keyboard

# LOADING RAG
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
llm = OllamaLLM(model="dolphin3")

print("BRbot ready.\n")
print("Say 'exit' to stop.\n")
stop_speaking = False

def speak_interruptible(text):
    global stop_speaking

    stop_speaking = False

    def run():
        global stop_speaking
        speak(text)

    thread = threading.Thread(target=run)
    thread.start()

    print("Press 's' to stop speaking")

    while thread.is_alive():
        if keyboard.is_pressed('s'):
            stop_speaking = True
            print("Speech interrupted")
            break

while True:
    mode = input("\nPress ENTER to speak OR type your question: ")
    if mode.strip()!="":
        user_query = mode
    else:
        user_query = listen()

    print("You:", user_query)

    if user_query.lower() in ["exit", "stop", "bye"]:
        speak("Goodbye.")
        break

    docs = retriever.invoke(user_query)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are brobot.

Use the provided context if relevant.
If not, answer using your own knowledge.

Context:
{context}

Question:
{user_query}

Answer:
"""

    response = llm.invoke(prompt)

    print("Bbot:", response, "\n")

    speak_interruptible(response)