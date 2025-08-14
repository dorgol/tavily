from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import numpy as np
from typing import List, Tuple, Dict
import json
from llm_providers.openai_provider import OpenAIProvider
from llm_providers.anthropic_provider import AnthropicProvider


def embed_texts(texts: List[str], model_name: str = 'paraphrase-multilingual-mpnet-base-v2') -> np.ndarray:
    """Generate embeddings for texts"""
    model = SentenceTransformer(model_name)

    # Take first 500 chars to speed up embedding
    short_texts = [text[:500] for text in texts]
    embeddings = model.encode(short_texts)

    return embeddings


def cluster_with_dbscan(embeddings: np.ndarray, eps: float = 0.5, min_samples: int = 3) -> List[int]:
    """Cluster embeddings using DBSCAN (automatically finds number of clusters)"""

    # Standardize embeddings for better DBSCAN performance
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    cluster_labels = dbscan.fit_predict(embeddings_scaled)

    return cluster_labels.tolist()


def get_cluster_label_from_llm(samples: List[str], api_provider: str = 'openai') -> Dict:
    """Get cluster label from LLM API with structured response"""

    samples_text = "\n".join([f"Sample {i + 1}: {sample[:200]}..." for i, sample in enumerate(samples)])

    prompt = f"""
    Analyze these text samples and categorize what type of content this represents.

    {samples_text}

    Respond with a JSON object in this exact format:
    {{
        "category": "brief category name (1-2 words)",
        "description": "short description of what this content type represents"
    }}

    Only return valid JSON, nothing else.
    """

    try:
        if api_provider == 'openai':
            provider = OpenAIProvider()
        elif api_provider == 'anthropic':
            provider = AnthropicProvider()
        else:
            raise ValueError(f"Unsupported provider: {api_provider}")

        response = provider.call(prompt, max_tokens=100, temperature=0.3)

        # Try to parse the JSON response
        try:
            result = json.loads(response.content)
            return {
                'category': result.get('category', 'unknown'),
                'description': result.get('description', 'No description provided')
            }
        except json.JSONDecodeError:
            return {
                'category': 'parse_error',
                'description': f'Could not parse JSON response: {response.content[:100]}'
            }

    except Exception as e:
        return {
            'category': 'api_error',
            'description': f'API call failed: {str(e)}'
        }


def classify_content_types(texts: List[str], eps: float = 0.5, min_samples: int = 3,
                           api_provider: str = 'openai') -> Tuple[List[int], Dict]:
    """
    Full pipeline: embed -> cluster -> label
    Returns: (cluster_assignments, cluster_labels_dict)
    """

    # Step 1: Generate embeddings
    embeddings = embed_texts(texts)

    # Step 2: Cluster with DBSCAN
    clusters = cluster_with_dbscan(embeddings, eps=eps, min_samples=min_samples)

    # Step 3: Get representative samples for each cluster
    cluster_samples = {}
    for i, cluster in enumerate(clusters):
        if cluster not in cluster_samples:
            cluster_samples[cluster] = []
        if len(cluster_samples[cluster]) < 3:  # Keep 3 samples per cluster
            cluster_samples[cluster].append(texts[i])

    # Step 4: Get labels from LLM
    cluster_labels = {}
    for cluster_id, samples in cluster_samples.items():
        if cluster_id == -1:  # DBSCAN noise cluster
            cluster_labels[cluster_id] = {
                'category': 'noise',
                'description': 'Uncategorized or outlier content'
            }
        else:
            cluster_labels[cluster_id] = get_cluster_label_from_llm(samples, api_provider)

    return clusters, cluster_labels