import time
import json
import numpy as np
import pickle
from numpy.linalg import norm

from utils import evaluate_clustering_result


def cosine(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))


def update_centroid(cluster_images, dataset):
    vectors = [dataset[image] for image in cluster_images]
    return np.mean(vectors, axis=0)


def cluster_data(features_file, min_cluster_size, iterations=10):
    with open(features_file, "rb") as fin:
        dataset = pickle.load(fin)

    min_similarity = 0.74

    clusters = {}
    centroids = {}
    assignments = {}
    next_cluster_id = 0

    for i in range(iterations):
        for image in dataset:
            feature_vector = dataset[image]

            best_cluster = None
            best_similarity = -1

            for cluster_id, centroid in centroids.items():
                similarity = cosine(feature_vector, centroid)

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_cluster = cluster_id

            previous_cluster = assignments.get(image)

            if best_similarity > min_similarity:
                if previous_cluster != best_cluster:
                    if previous_cluster is not None:
                        clusters[previous_cluster].remove(image)

                    clusters[best_cluster].append(image)
                    assignments[image] = best_cluster

                    centroids[best_cluster] = update_centroid(clusters[best_cluster], dataset)

                    if previous_cluster is not None:
                        if len(clusters[previous_cluster]) > 0:
                            centroids[previous_cluster] = update_centroid(clusters[previous_cluster], dataset)
                        else:
                            del centroids[previous_cluster]

            else:
                if previous_cluster is None:
                    clusters[next_cluster_id] = [image]
                    centroids[next_cluster_id] = feature_vector
                    assignments[image] = next_cluster_id
                    next_cluster_id += 1

    cluster2filenames = {}

    new_cluster_id = 0

    for cluster_id, images in clusters.items():
        if len(images) >= min_cluster_size:
            cluster2filenames[new_cluster_id] = images
            new_cluster_id += 1

    return cluster2filenames


if __name__ == '__main__':
    start = time.time()

    with open('config.json', 'r', encoding='utf8') as json_file:
        config = json.load(json_file)

    result = cluster_data(config['features_file'],
                          config['min_cluster_size'],
                          config['max_iterations'])

    evaluation_scores = evaluate_clustering_result(config['labels_file'], result)  # implemented
    
    print(f'total time: {round(time.time()-start, 0)} sec')
