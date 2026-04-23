# Synthetic Data Factory

LLM-powered synthetic data generation pipeline: instruction generation, response synthesis, quality filtering, deduplication (MinHash), contamination detection, and dataset curation for fine-tuning.

## What This Covers

- Seed instruction generation from topics/taxonomies
- Response synthesis with multiple LLM passes
- Quality filtering: length, coherence, instruction-following score
- Deduplication: MinHash LSH for near-duplicate removal
- Contamination detection: n-gram overlap with benchmark datasets
- Dataset statistics and quality reports
- Export to HuggingFace Datasets format

## Structure

```
├── src/
│   ├── generation/
│   │   ├── seed_generator.py  # Seed instruction generation
│   │   ├── response_synth.py  # Response synthesis
│   │   └── evol_instruct.py   # Evol-Instruct style evolution
│   ├── filtering/
│   │   ├── quality_filter.py  # Quality scoring & filtering
│   │   ├── dedup.py           # MinHash deduplication
│   │   └── contamination.py   # Benchmark contamination check
│   ├── curation/
│   │   ├── diversity.py       # Diversity sampling
│   │   └── balancer.py        # Category balancing
│   ├── export/
│   │   └── hf_export.py       # Export to HF Datasets
│   └── reporting/
│       └── stats.py           # Dataset statistics & reports
├── configs/
│   └── generation_config.yaml
├── data/
│   └── seeds/                 # Seed topics and taxonomies
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
# Generate synthetic instruction dataset
python -m src.generation.seed_generator --topics data/seeds/topics.json --num 1000
python -m src.generation.response_synth --input outputs/seeds.jsonl
# Filter and deduplicate
python -m src.filtering.quality_filter --input outputs/raw.jsonl --min_score 0.7
python -m src.filtering.dedup --input outputs/filtered.jsonl
# Check for contamination
python -m src.filtering.contamination --input outputs/deduped.jsonl
```
