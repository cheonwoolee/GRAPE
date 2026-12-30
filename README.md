# Streaming Virtual Metrology via Lightweight Adaptation under Temporal Distribution Shifts

Official implementation of **GRAPE** (Global Regression with Adaptive Prediction Enhancement), presented in our [IEEE BigData 2026 paper](https://arxiv.org/abs/2611.00806).

## Installation

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
```

## Usage

Pass a prepared feature cache (`.pkl` file or split directory) to `--feature-cache`.

```bash
python run.py --feature-cache /path/to/features.pkl
```

## Citation

```bibtex
@inproceedings{choi2026streaming,
  author    = {Choi, Doyun and Lee, Cheonwoo and Han, Younghyun and Han, Kiwook and
               Park, Jinkook and Ryu, Sungyoon and Sohn, Younghoon and Yoo, Jaemin},
  title     = {Streaming Virtual Metrology via Lightweight Adaptation under Temporal Distribution Shifts},
  booktitle = {2026 IEEE International Conference on Big Data (BigData)},
  year      = {2026},
  publisher = {IEEE}
}
```

## License

The source code is licensed under the [Apache License 2.0](LICENSE).
