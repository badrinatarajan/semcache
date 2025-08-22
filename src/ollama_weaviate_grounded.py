# Weaviate local DB store with ollama using mxbai-embed-large embedding and deepseek-r1 as the generative model
import weaviate
import weaviate.classes as wvc
import ollama
import os
import sys
from langchain_community.document_loaders import YoutubeLoader
from langchain_community.document_loaders.youtube import TranscriptFormat
from semcache import *
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("ollama_weaviate_grounded")

COLLECTION_NAME = "VideoCollectionSDWAN2md"

LINK="https://www.youtube.com/watch?v=dq-qA4vEpN0" #what is SDWAN

# Ollama embeddings -for storage in cache
def ollama_embed(text: str) -> np.ndarray:
    emb = ollama.embeddings(model="mxbai-embed-large", prompt=text)["embedding"]
    return np.array(emb, dtype=np.float32)

def connect_and_get_client():
    client = weaviate.connect_to_local() # Connect to our local database
    return client

def load_doc(link):
    loader = YoutubeLoader.from_youtube_url(
    link,
    add_video_info=False,
    transcript_format=TranscriptFormat.CHUNKS,
    chunk_size_seconds=60,
    )
    l = loader.load_and_split()
    return (l)

# Create a new data collection
def create_collection(client):
    if client.collections.exists(COLLECTION_NAME):
        collection = client.collections.get(COLLECTION_NAME)
        logger.debug(f'Using existing collection...{collection}')
    else:    
        try :
            logger.info('Creating collection....')
            collection = client.collections.create(
                name = COLLECTION_NAME, # Name of the data collection
                properties=[
                    wvc.config.Property(
                        name="text",
                        data_type=wvc.config.DataType.TEXT
                    ),
                    wvc.config.Property(
                        name="source",
                        data_type=wvc.config.DataType.TEXT
                    ),
                    wvc.config.Property(
                        name="start_seconds",
                        data_type=wvc.config.DataType.INT
                    ),
                    wvc.config.Property(
                        name="start_timestamp",
                        data_type=wvc.config.DataType.TEXT
                    ),
                ]
            )
        except  weaviate.exceptions.WeaviateBaseError as e:
            return {
            "status": "error",
            "error_message": str(e),
            "message": f"Failed to create collection: {str(e)}"
            }   
    logger.debug(f'returning collection {collection}')
    return {
                "status": "success",
                "collection": collection,
                "message": f"Successfully created or retrieved collection {COLLECTION_NAME}"
            } 
    
def close_connection(client):
    client.close()    

def generate_embeddings_and_add_to_collection(docs, collection):

    logger.info(f'Importing {len(docs)} chunk objects')
    batch_err = False
    with collection.batch.fixed_size(batch_size=200) as batch:
            for item in docs:
                # Generate embeddings
                pc = item.page_content
                md = item.metadata
                source = md.get('source','Not available')
                start_seconds = md.get('start_seconds', 0)
                start_timestamp = md.get('start_timestamp', 'Not available')
                #print(f'Adding object with source {source} start_seconds {start_seconds} start_timestamp {start_timestamp}')
                response = ollama.embeddings(model ="mxbai-embed-large",
                                                prompt = pc)

                # Add data object with text and embedding
                batch.add_object(
                        properties = {  "text" : pc, 
                                        "source":source,
                                        "start_seconds":start_seconds, 
                                        "start_timestamp":start_timestamp},
                        vector = response["embedding"],
                    )
                if batch.number_errors > 10:
                        batch_err= True
                        logger.error("Batch import stopped due to excessive errors.")
                        break
    if batch_err:
        return {
            "status": "error",
            "message": "Failed to add objects to collection"
            } 
    return {
        "status":"success",
        "message":f"Successfully generated embeddings for collection {COLLECTION_NAME}"
    }
    
def retrieve_doc(collection, prompt):
    
    # Generate an embedding for the prompt and retrieve the most relevant doc
    response = ollama.embeddings(
    model = "mxbai-embed-large",
    prompt = prompt,
    )
    
    results = collection.query.near_vector(near_vector = response["embedding"],
                                        limit = 10, distance=0.7)

    #print(f'results [{results.objects}], num of objects [{len(results.objects)}]')

    data = ''
    metadata = []
    for idx, item in enumerate(results.objects):
        source = item.properties.get('source')
        start_timestamp = item.properties.get('start_timestamp')
        start_seconds = item.properties.get('start_seconds')
        # print(f"idx {idx} text {item.properties['text']},"
        #        f"source {source}, "
        #        f"start_timestamp {start_timestamp}," 
        #        f"start_seconds {start_seconds} \n")
        data = data + ' '+ str(item.properties['text'])
        metadata.append((source, start_timestamp, start_seconds))
    if len(results.objects):
        return data, metadata

    return None

def generate_content(prompt_template):
    
    output = ollama.generate(
      #model = "deepseek-r1",
      model = "llama3.2",
      prompt = prompt_template,
    )

    #print(output['response'])
    return output['response']

def check_status(val, c):
    if val.get('status') == 'error':
        close_connection(c)
        sys.exit()

def get_status(status, msg):
     return {
            "status": status,
            "message": str(msg)
        }

def must_init():
    if  COLLECTION_NAME == 'None':
        return get_status("error", "failed to get COLLECTION_NAME") 
   

    return get_status("success", "All env vars present")                


def main():
    st = must_init()
    if st.get('status') != 'success':
        logger.error(f'Initialization error, err = {st.get("message")}')
        sys.exit(0)

    c= connect_and_get_client()
    rc = create_collection(c)
    if rc.get('status') != 'success':
        logger.error(f'DB error, err = {rc.get("message")}')
        sys.exit(0)
    logger.info(f'rc {rc}')
    cache = SemanticCache(embed_fn=ollama_embed, llm_fn=generate_content, ttl_seconds=30, herd_wait_seconds=5)

    collection = rc.get('collection')
    if collection == None:
        logger.error('DB error, collection not available')
        sys.exit(0)

    num_objects = len(collection)
    logger.debug(f'Found {num_objects} objects inserted in the collection')
    if num_objects == 0 :
        docs = load_doc(LINK)
        rc = generate_embeddings_and_add_to_collection(docs, collection)
        if rc.get('status') != 'success':
            logger.error(f'Embeddings error = {st.get("message")}')
            sys.exit(0)

    prompt =  "what are the advantages of SDWAN over MPLS"   
    context_data , metadata = retrieve_doc(collection, prompt)
    logger.debug(f'Retrieved data {context_data}')

    if context_data == None:
        logger.warning('Could not get enough context from the video')

    else:        
        #Generate content using retrieved data:
        
        #prompt = "Give a executive summary of the advantages of SDWAN over MPLS"
        #prompt = "Summarize the advantages of SDWAN over MPLS"
        #prompt = "What are the advantages of SDWAN over MPLS"
        prompt ="Why should I use SDWAN over MPLS"
        #prompt = "Summarize SDWAN in 3 sentences"
        #prompt = "What are the disadvantages of MPLS compared to SDWAN"
        prompt_template ="Generate a response to the following prompt using the context data: " + context_data + \
                            f" Respond to this prompt: \"{prompt}\""
        
        t = time.time()
        response = cache.get_response(prompt_template, threshold=0.8, allow_stale=True, ttl_override=60)
        delta = time.time() - t
        logger.info(f'Got response in {delta} seconds')

        logger.info(f'Response: {response}\n')
        logger.info(f'Sources: {metadata}\n')
       
    close_connection(c)

if __name__== '__main__':
    main()
