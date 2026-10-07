# DLRM paper notes

Source: Naumov et al. (2019), [Deep Learning Recommendation Model for Personalization and Recommendation Systems](https://arxiv.org/html/1906.00091v1), particularly Sections 2.2–2.3 and 3. These notes describe the architecture, not a reproduction of the paper's performance numbers.

- Categorical fields become vectors of a shared dimension. A bottom MLP transforms numerical inputs into a vector of that same dimension.
- Distinct feature vectors interact through dot products. The resulting scalar interactions are concatenated with the processed dense vector, then consumed by a top MLP and sigmoid.
- Compared with simply concatenating embeddings, this structure supplies explicit second-order feature compatibility scores. It connects factorization-style interactions with nonlinear prediction.
- The paper also discusses large embedding tables, memory bandwidth, and distributing embeddings separately from MLP computation. That distributed system is outside this small CPU experiment.

Implementation mapping: `DLRM.bottom_mlp`, `DLRM.embeddings`, `DotInteraction.forward`, and `DLRM.top_mlp` correspond to the four components. Each provided categorical field contains one token, so ordinary `nn.Embedding` suffices. The implementation uses unique off-diagonal pairs and concatenates the dense representation directly. It does not copy a ready-made DLRM implementation or load pretrained weights.

Chosen widths, preprocessing, optimizer, initialization, early stopping and experiment budget are our own documented small-data choices. Do not claim that these hyperparameters or our results are prescribed by the paper.
