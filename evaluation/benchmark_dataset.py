
"""
Small ground-truth dataset for retrieval quality evaluation.

Each query contains:
- A natural-language question
- A concise keyword query
- Known relevant document chunks
"""

BENCHMARK_DATASET = [
    {
        "question": "How does Python support machine learning?",
        "keyword_query": "Python machine learning",
        "relevant": {
            ("python_research.txt", 0),
            ("machine_learning.txt", 0),
        },
    },
    {
        "question": "What are neural networks used for?",
        "keyword_query": "neural networks",
        "relevant": {
            ("neural_networks.txt", 0),
            ("deep_learning.txt", 0),
        },
    },
    {
        "question": "How can network security be improved?",
        "keyword_query": "network security",
        "relevant": {
            ("network_security.txt", 0),
            ("cybersecurity.txt", 0),
        },
    },
    {
        "question": "How does data cleaning improve data analysis?",
        "keyword_query": "data cleaning",
        "relevant": {
            ("data_cleaning.txt", 0),
            ("data_analysis.txt", 0),
        },
    },
]
