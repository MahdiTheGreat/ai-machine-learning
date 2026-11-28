# Recommender Systems

Collaborative and content-based recommendation engines with hybrid cold-start mitigation.

## System Design
- **Collaborative Filtering:** Implemented user-item interaction modeling and matrix factorization techniques for personalized rating prediction.
- **Content-Based Filtering:** Extracted genre and item metadata vectors to compute cosine similarities for item recommendations.
- **Hybrid Strategy & Cold-Start:** Integrated hybrid blending to address the cold-start problem for new users and sparse items, dynamically switching from content priors to collaborative signals as user interaction density increases.
