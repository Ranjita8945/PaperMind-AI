import json
from hybrid_retriever import HybridRetriever

retriever = HybridRetriever()


# Load evaluation questions
with open("data/evaluation_questions.json", "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)


top_k = 5

total_hits = 0
total_precision = 0
total_reciprocal_rank = 0


for item in evaluation_data:

    question = item["question"]
    relevant_pages = item["relevant_pages"]
    relevant_chunk_ids = item.get("relevant_chunk_ids", [])

    # Retrieve top 5 chunks
    results = retriever.hybrid_retrieve(question, top_k=top_k)

    # Extract retrieved chunk IDs and pages
    retrieved_chunk_ids = [
        result["chunk_id"]
        for result in results
    ]

    retrieved_pages = [
        result["page_number"]
        for result in results
    ]

    # Determine relevance using chunk IDs when available
    if relevant_chunk_ids:

        relevance = [
            chunk_id in relevant_chunk_ids
            for chunk_id in retrieved_chunk_ids
        ]

    else:

        # Fallback to page-level evaluation
        relevance = [
            page in relevant_pages
            for page in retrieved_pages
        ]

    # Precision@5
    relevant_retrieved = sum(relevance)

    precision = relevant_retrieved / top_k
    total_precision += precision

    # Hit@5
    hit = any(relevance)

    if hit:
        total_hits += 1

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, is_relevant in enumerate(relevance, start=1):

        if is_relevant:
            reciprocal_rank = 1 / rank
            break

    total_reciprocal_rank += reciprocal_rank

    # Display results
    print("\nQuestion:", question)
    print("Relevant pages:", relevant_pages)
    print("Retrieved chunk IDs:", retrieved_chunk_ids)
    print("Retrieved pages:", retrieved_pages)
    print("Hit@5:", int(hit))
    print("Precision@5:", round(precision, 2))
    print("Reciprocal Rank:", round(reciprocal_rank, 2))


# Calculate final metrics
total_questions = len(evaluation_data)

hit_at_5 = total_hits / total_questions
precision_at_5 = total_precision / total_questions
mrr = total_reciprocal_rank / total_questions


print("\n======== EVALUATION SUMMARY ========")

print("Total questions:", total_questions)
print("Successful hits:", total_hits)
print("Hit@5:", round(hit_at_5, 3))
print("Precision@5:", round(precision_at_5, 3))
print("MRR:", round(mrr, 3))