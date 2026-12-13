# AMR AI Research Platform: Glossary

| Term | Plain Meaning | Why it Matters |
| :--- | :--- | :--- |
| **Antimicrobial Resistance (AMR)** | Bacteria change so a drug no longer kills or stops them. | The problem the project studies. |
| **Resistance Mechanism** | How they do it: enzymes that destroy the drug (e.g. beta-lactamases), pumps that expel it (efflux), altered drug targets, reduced uptake. | Tells you which proteins matter. |
| **Drug Target** | A bacterial protein a drug binds to disable, usually one the cell needs to live. | The unit your target-analysis module ranks. |
| **Multi-target Antibiotic** | One compound hitting two or more essential targets, so resistance needs several mutations at once. | The research hypothesis; harder to evaluate than single-target. |
| **Protein Sequence** | A protein written as a string of 20 amino-acid letters. | Input to protein language models. |
| **Protein Language Model (PLM)** | A neural network trained on millions of sequences to predict masked amino acids. | Produces numeric summaries (embeddings) of proteins. |
| **Embedding** | A vector of numbers summarising a sequence; similar proteins get nearby vectors. | Powers similarity search and simple classifiers. |
| **RAG** | Retrieval-Augmented Generation: finds relevant text first, then an LLM answers using that text. | Gives grounded, referenced answers about the literature. |
| **SMILES** | A text string that encodes a molecule's structure. | Input format for compound property models. |
| **MIC** | Minimum Inhibitory Concentration: lowest drug dose that stops visible bacterial growth. | The experimental measure predictions are compared against. |
