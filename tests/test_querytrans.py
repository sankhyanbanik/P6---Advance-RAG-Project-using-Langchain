from app.retrieval.query_transform import transform_query

query = "AI pdf explain"

new_query = transform_query(query)

print(new_query)