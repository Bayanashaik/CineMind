import os
import pymongo

uri = os.getenv("MONGODB_URI")
client = pymongo.MongoClient(uri)

db = client.sample_mflix
print("Movies count:", db.movies.count_documents({}))
