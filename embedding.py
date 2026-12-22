from sentence_transformers import SentenceTransformer, util
import dotenv
dotenv.load_dotenv()

# Run on the CPU: this PyTorch build's Apple GPU (MPS) backend calls an API
# missing on this macOS version and crashes with an NSException
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embedding).item()

        if similarity > closest_score:
            closest_score = similarity
            closest_index = index

    return sentences[closest_index]


def main():

    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day",
        "cats love me"
    ]

    query = 'I love cats'

    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    # closest_sim = find_closest(query,sentences)
    # print(f"closest_sim result:{closest_sim}")

    results = util.semantic_search(query_embedding, embeddings, top_k=2)
    # results has one list per query; results[0] holds the matches for our
    # single query, best match first. Each match is {'corpus_id', 'score'}.
    for match in results[0]:
        print(f"{sentences[match['corpus_id']]}  (score {match['score']:.3f})")


if __name__ == '__main__':
    main()
