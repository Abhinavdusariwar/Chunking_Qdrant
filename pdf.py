import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid
import os
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from qdrant_client.models import PointStruct
from groq import Groq
from ragas import evaluate
from ragas.metrics import faithfulness, faithfulness, answer_relevancy, context_recall, context_precision
from datasets import Dataset
from langchain_groq import ChatGroq
g_client = Groq(api_key = os.getenv("GROQ_API_KEY"))
doc = fitz.open("in.pdf")

sections = []
current_section = {"title": "Introduction", "content": ""}

all_font_sizes = []

# First pass: collect font sizes
for page in doc:
    blocks = page.get_text("dict")["blocks"]
    for block in blocks:
        if "lines" in block:
            for line in block["lines"]:
                for span in line["spans"]:
                    all_font_sizes.append(span["size"])

avg_font = sum(all_font_sizes) / len(all_font_sizes)

# Second pass: build structure
for page in doc:
    blocks = page.get_text("dict")["blocks"]

    for block in blocks:
        if "lines" in block:
            for line in block["lines"]:
                for span in line["spans"]:
                    text = span["text"].strip()
                    size = span["size"]

                    if not text:
                        continue

                    if size > avg_font + 1:  # header detected
                        sections.append(current_section)
                        current_section = {
                            "title": text,
                            "content": ""
                        }
                    else:
                        current_section["content"] += " " + text

sections.append(current_section)
splitter = RecursiveCharacterTextSplitter( chunk_size = 500, chunk_overlap= 100)

final_chunks = []
doc_id = str(uuid.uuid4())
for section in sections:
    chunks = splitter.split_text(section['content'])
    for i, chunk in enumerate(chunks):
        final_chunks.append(
        Document(
            page_content=chunk,
            metadata={
                "section": section["title"],
                "chunk_id": i, 
                "doc_id": doc_id
            }
        )
    )
embed = SentenceTransformer("BAAI/bge-small-en-v1.5")

client = QdrantClient(
    url="https://444d543e-d2ee-4060-ad43-fb65b65285e0.us-east-1-1.aws.cloud.qdrant.io:6333",
    api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.YXwRMD8gUEyAh7LilFfeWDCh1WaNA-zIU0FlkdnfoGY"
)

client.recreate_collection(
    collection_name = "Chunking", 
    vectors_config= VectorParams(size = 384, distance= Distance.EUCLID)
)
point =[]
for doc in final_chunks:
    vector = embed.encode_document(doc.page_content)
    point.append(PointStruct(
        id = str(uuid.uuid4()), 
        vector= vector, 
        payload= doc.metadata | {"text": doc.page_content}
    ))

client.upsert(
    collection_name = "Chunking", 
    points = point
)
query = "What is Deep Learning?"
query_v = embed.encode_query(query)
search_result = client.query_points(
    collection_name = "Chunking", 
    query = query_v, limit =3
)
for doc in search_result.points:
    
    print("Score:", doc.score)
co = [doc.payload["text"] for doc in search_result.points]
context = "\n\n".join(co)
prompt =f"""
your a AI Assistant give me accurate concise information based on context minimum 20  words, if not available say do not know context :{context} question:{query}"""

llm = g_client.chat.completions.create(
    model="llama-3.1-8b-instant", messages = [{"role":"user", "content": prompt}], temperature = 0.2
)
model_an = llm.choices[0].message.content
print(model_an)
r_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
    
)
refer = """Deep learning is a type of machine learning that utilizes biologically inspired artificial neural networks to process complex data, enabling computers to learn 
and improve on their own by running inputs through multiple layers of interconnected nodes, or neurons, which progressively extract higher-level features from raw input, allowing for applications in various subfields of artificial intelligence, including computer vision, speech recognition, natural language processing, and image classification."""
data = {
    "user_input": [query], 
    "response":[model_an], 
    "retrieved_contexts":[co], "reference" : [refer]}
dataset = Dataset.from_dict(data)

res = evaluate(dataset, metrics=[faithfulness, context_precision, 
        context_recall], llm=r_llm, embeddings = embed, raise_exceptions = False
    )
print(res)
