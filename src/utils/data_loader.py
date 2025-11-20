"""Data loading utilities."""

import os
import json
from typing import List, Dict, Tuple


def prepare_corpus() -> None:
    """Prepare corpus directory with sample documents."""
    corpus_path = "data/corpus"
    os.makedirs(corpus_path, exist_ok=True)

    # Create sample documents if they don't exist
    if not any(os.listdir(corpus_path)):
        create_sample_corpus(corpus_path)


def create_sample_corpus(corpus_path: str) -> None:
    """
    Create sample corpus documents for demo/testing.

    Args:
        corpus_path: Path to corpus directory
    """
    documents = {
        "doc_1_machine_learning.txt": """Machine Learning Fundamentals

Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and learn from it.

Key Concepts:
- Supervised Learning: Training with labeled data
- Unsupervised Learning: Finding patterns in unlabeled data
- Reinforcement Learning: Learning through interaction and rewards

Applications include image recognition, natural language processing, recommendation systems, and autonomous vehicles.

The process involves: data collection, preprocessing, feature engineering, model training, evaluation, and deployment.""",

        "doc_2_neural_networks.txt": """Neural Networks and Deep Learning

Neural networks are computational systems inspired by biological neural networks. They consist of interconnected nodes (neurons) organized in layers.

Architecture:
- Input Layer: Receives data
- Hidden Layers: Process information
- Output Layer: Produces predictions

Deep learning uses multiple hidden layers to learn complex patterns. Common architectures include:
- Convolutional Neural Networks (CNN): For image processing
- Recurrent Neural Networks (RNN): For sequential data
- Transformers: For natural language processing

Training uses backpropagation to adjust weights and minimize loss.""",

        "doc_3_nlp_basics.txt": """Natural Language Processing Basics

NLP is a branch of AI that deals with the interaction between computers and human language. It enables machines to understand, interpret, and generate human language.

Core Tasks:
- Tokenization: Breaking text into words/phrases
- Part-of-speech tagging: Identifying word types
- Named entity recognition: Finding people, places, organizations
- Sentiment analysis: Determining emotional tone
- Machine translation: Converting between languages

Techniques include:
- Rule-based methods: Using linguistic rules
- Statistical methods: Using probability and patterns
- Neural methods: Using deep learning models

Modern NLP relies heavily on transformer models like BERT and GPT.""",

        "doc_4_data_science.txt": """Data Science Workflow

Data science combines statistics, mathematics, and programming to extract insights from data.

The typical workflow:
1. Define Problem: Understand business objectives
2. Collect Data: Gather relevant information
3. Explore Data: Analyze patterns and distributions
4. Prepare Data: Clean and transform
5. Model: Build predictive or descriptive models
6. Evaluate: Assess model performance
7. Deploy: Put model into production
8. Monitor: Track performance over time

Tools include Python, R, SQL, and visualization libraries like Matplotlib and Tableau.

Key metrics:
- Accuracy: Percentage of correct predictions
- Precision: True positives / (true positives + false positives)
- Recall: True positives / (true positives + false negatives)
- F1 Score: Harmonic mean of precision and recall""",

        "doc_5_computer_vision.txt": """Computer Vision Overview

Computer vision enables machines to understand and analyze visual information from images and videos.

Main Tasks:
- Image classification: Categorizing images
- Object detection: Finding and locating objects
- Semantic segmentation: Pixel-level classification
- Instance segmentation: Identifying individual objects
- Image generation: Creating new images

Techniques:
- Feature extraction: Identifying important patterns
- CNNs: Most common architecture
- Transfer learning: Using pre-trained models
- Data augmentation: Increasing training data

Applications include medical imaging, autonomous vehicles, surveillance, and retail analytics.""",

        "doc_6_reinforcement_learning.txt": """Reinforcement Learning Principles

Reinforcement learning (RL) trains agents to make sequences of decisions by rewarding desired behaviors and punishing undesired ones.

Key Components:
- Agent: Learns and makes decisions
- Environment: The world the agent interacts with
- State: Current situation
- Action: Available moves
- Reward: Feedback signal
- Policy: Strategy for action selection

Algorithms:
- Q-Learning: Learning action values
- Policy Gradient: Direct policy optimization
- Actor-Critic: Combining value and policy methods
- Deep RL: Using neural networks

Applications: Game playing, robotics, autonomous systems, resource optimization.""",

        "doc_7_distributed_systems.txt": """Distributed Systems Concepts

Distributed systems consist of multiple independent computers working together to achieve common goals.

Challenges:
- Concurrency: Multiple processes happening simultaneously
- Consistency: Data remains synchronized
- Fault tolerance: System continues despite failures
- Scalability: Handling increased load

Key Concepts:
- Replication: Copies of data across nodes
- Partitioning: Dividing data across nodes
- Consensus: Agreeing on system state
- Load balancing: Distributing work

Technologies: Kubernetes, Cassandra, Spark, and message queues like Kafka.""",

        "doc_8_cloud_computing.txt": """Cloud Computing Services

Cloud computing delivers computing resources over the internet on-demand.

Service Models:
- Infrastructure as a Service (IaaS): Virtual machines and storage
- Platform as a Service (PaaS): Development environments
- Software as a Service (SaaS): Applications accessible via web

Deployment Models:
- Public Cloud: Shared infrastructure
- Private Cloud: Dedicated infrastructure
- Hybrid Cloud: Mix of public and private

Providers: AWS, Microsoft Azure, Google Cloud Platform, IBM Cloud

Benefits: Scalability, cost-efficiency, reliability, accessibility.""",

        "doc_9_database_design.txt": """Database Design Principles

Databases organize and store data efficiently, allowing reliable retrieval and manipulation.

Database Types:
- Relational: Structured data in tables (SQL)
- NoSQL: Flexible, unstructured data
- Graph: Connected data
- Time-series: Data indexed by time

Design Principles:
- Normalization: Reducing data redundancy
- Indexing: Speeding up queries
- Partitioning: Distributing data
- Caching: Storing frequently accessed data

Query Optimization:
- Index selection
- Query execution plans
- Aggregation strategies""",

        "doc_10_api_design.txt": """REST API Design Best Practices

RESTful APIs enable communication between software systems using HTTP.

Principles:
- Resources: Data entities (users, posts, etc.)
- HTTP Methods: GET (read), POST (create), PUT (update), DELETE (delete)
- Status Codes: 200 (OK), 201 (created), 400 (bad request), 404 (not found), 500 (error)
- Statelessness: Each request is independent

Best Practices:
- Version APIs: /api/v1/, /api/v2/
- Use consistent naming: /api/users, /api/posts
- Include pagination: ?page=1&limit=10
- Provide filtering: ?status=active
- Return meaningful errors
- Document thoroughly
- Implement authentication and authorization

Security:
- HTTPS encryption
- Rate limiting
- Input validation
- SQL injection prevention""",
    }

    for filename, content in documents.items():
        filepath = os.path.join(corpus_path, filename)
        if not os.path.exists(filepath):
            with open(filepath, "w") as f:
                f.write(content)
            print(f"Created {filename}")


def load_questions(questions_path: str) -> List[Dict]:
    """
    Load questions from JSON file.

    Args:
        questions_path: Path to questions.json

    Returns:
        List of question dictionaries
    """
    try:
        with open(questions_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Questions file not found: {questions_path}")
        return []
    except json.JSONDecodeError:
        print(f"Invalid JSON in {questions_path}")
        return []


def load_gold_answers(answers_path: str) -> Dict[str, str]:
    """
    Load gold answers from JSON file.

    Args:
        answers_path: Path to gold_answers.json

    Returns:
        Dictionary mapping question IDs to answers
    """
    try:
        with open(answers_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Gold answers file not found: {answers_path}")
        return {}
    except json.JSONDecodeError:
        print(f"Invalid JSON in {answers_path}")
        return {}


def create_sample_questions_and_answers() -> Tuple[List[Dict], Dict[str, str]]:
    """
    Create sample questions and gold answers if they don't exist.

    Returns:
        Tuple of (questions list, gold answers dict)
    """
    questions = [
        {
            "id": "q1",
            "question": "What are the main types of machine learning?",
            "gold_chunks": ["doc_1_machine_learning_chunk_0"]
        },
        {
            "id": "q2",
            "question": "What is deep learning and what are its applications?",
            "gold_chunks": ["doc_2_neural_networks_chunk_0", "doc_2_neural_networks_chunk_1"]
        },
        {
            "id": "q3",
            "question": "Name key tasks in natural language processing.",
            "gold_chunks": ["doc_3_nlp_basics_chunk_0"]
        },
        {
            "id": "q4",
            "question": "What are the steps in a data science workflow?",
            "gold_chunks": ["doc_4_data_science_chunk_0", "doc_4_data_science_chunk_1"]
        },
        {
            "id": "q5",
            "question": "What is computer vision and its applications?",
            "gold_chunks": ["doc_5_computer_vision_chunk_0", "doc_5_computer_vision_chunk_1"]
        },
        {
            "id": "q6",
            "question": "What are the key components of reinforcement learning?",
            "gold_chunks": ["doc_6_reinforcement_learning_chunk_0"]
        },
        {
            "id": "q7",
            "question": "What are the main challenges in distributed systems?",
            "gold_chunks": ["doc_7_distributed_systems_chunk_0"]
        },
        {
            "id": "q8",
            "question": "Explain different cloud computing service models.",
            "gold_chunks": ["doc_8_cloud_computing_chunk_0", "doc_8_cloud_computing_chunk_1"]
        },
        {
            "id": "q9",
            "question": "What are the main types of databases?",
            "gold_chunks": ["doc_9_database_design_chunk_0"]
        },
        {
            "id": "q10",
            "question": "What are REST API design best practices?",
            "gold_chunks": ["doc_10_api_design_chunk_0", "doc_10_api_design_chunk_1"]
        }
    ]

    gold_answers = {
        "q1": "Machine learning has three main types: supervised learning (training with labeled data), unsupervised learning (finding patterns in unlabeled data), and reinforcement learning (learning through interaction and rewards).",
        "q2": "Deep learning uses multiple hidden layers in neural networks to learn complex patterns. It's particularly effective for image recognition, natural language processing, and autonomous vehicles.",
        "q3": "Key NLP tasks include tokenization, part-of-speech tagging, named entity recognition, sentiment analysis, and machine translation.",
        "q4": "The data science workflow consists of: define problem, collect data, explore data, prepare data, model, evaluate, deploy, and monitor.",
        "q5": "Computer vision enables machines to understand visual information. Main tasks include image classification, object detection, and segmentation. It has applications in medical imaging, autonomous vehicles, and surveillance.",
        "q6": "Key components of reinforcement learning are: agent (learns and makes decisions), environment (the world), state (current situation), action (available moves), reward (feedback), and policy (strategy for action selection).",
        "q7": "Main challenges in distributed systems include: concurrency (multiple processes), consistency (data synchronization), fault tolerance (handling failures), and scalability (increasing load).",
        "q8": "Cloud computing service models include IaaS (virtual machines), PaaS (development environments), and SaaS (web applications). Deployment can be public, private, or hybrid.",
        "q9": "Main database types are: relational (structured data in tables), NoSQL (flexible data), graph (connected data), and time-series (time-indexed data).",
        "q10": "REST API best practices include: using resources and HTTP methods, providing status codes, maintaining statelessness, versioning APIs, including pagination and filtering, documenting thoroughly, and implementing security measures."
    }

    return questions, gold_answers
